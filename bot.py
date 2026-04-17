"""
Telegram-бот: голосовые и аудио (в т.ч. пересланные) → текст.

Распознавание: Groq (Whisper, есть бесплатный tier) или OpenAI — см. .env.example.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Загружаем из папки, где лежит bot.py (не из текущей директории терминала).
# Сначала .env, затем .env.example — недостающие ключи подтянутся (override=False).
_ROOT = Path(__file__).resolve().parent
_env_main = _ROOT / ".env"
_env_example = _ROOT / ".env.example"
for _path in (_env_main, _env_example):
    if _path.is_file():
        load_dotenv(_path, override=False)
if not _env_main.is_file() and _env_example.is_file():
    logger.warning(
        "Используется только .env.example. Лучше скопировать его в .env и хранить секреты там, "
        "чтобы случайно не закоммитить токены."
    )

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
# groq | openai — если заданы оба ключа, выбирает провайдера; иначе: сначала Groq при наличии ключа
TRANSCRIPTION_PROVIDER = os.environ.get("TRANSCRIPTION_PROVIDER", "").strip().lower()
GROQ_WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip()

GROQ_OPENAI_BASE = "https://api.groq.com/openai/v1"

# Лимит вложения (Groq free ~25 МБ; OpenAI ~25 МБ)
MAX_WHISPER_BYTES = 24 * 1024 * 1024


def _resolve_ffmpeg_exe() -> str | None:
    """Системный ffmpeg или бинарник из пакета imageio-ffmpeg (удобно на Windows)."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _extract_audio_mp3_from_video(src: Path, dst: Path) -> bool:
    """Достаёт аудиодорожку из mp4 (кружок) в mono mp3 для Whisper."""
    dst.unlink(missing_ok=True)
    ffmpeg = _resolve_ffmpeg_exe()
    if not ffmpeg:
        logger.warning("ffmpeg не найден: кружок будет отправлен как mp4 (может не сработать у провайдера)")
        return False
    try:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(src),
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "5",
                str(dst),
            ],
            check=True,
            timeout=300,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        stderr = ""
        if isinstance(e, subprocess.CalledProcessError) and e.stderr:
            stderr = e.stderr.decode(errors="replace")[:500]
        logger.warning("ffmpeg не извлёк аудио из кружка: %s %s", e, stderr)
        dst.unlink(missing_ok=True)
        return False
    ok = dst.is_file() and dst.stat().st_size > 0
    if not ok:
        dst.unlink(missing_ok=True)
    return ok


def _stt_client_and_model() -> tuple[OpenAI, str]:
    """Клиент OpenAI SDK + имя модели для audio.transcriptions."""
    use_openai = TRANSCRIPTION_PROVIDER == "openai"
    use_groq = TRANSCRIPTION_PROVIDER == "groq"

    if use_openai:
        if not OPENAI_API_KEY:
            raise RuntimeError("Выбран TRANSCRIPTION_PROVIDER=openai, но не задан OPENAI_API_KEY")
        return OpenAI(api_key=OPENAI_API_KEY), "whisper-1"

    groq_model = GROQ_WHISPER_MODEL or "whisper-large-v3-turbo"

    if use_groq:
        if not GROQ_API_KEY:
            raise RuntimeError("Выбран TRANSCRIPTION_PROVIDER=groq, но не задан GROQ_API_KEY")
        return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_OPENAI_BASE), groq_model

    if GROQ_API_KEY:
        return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_OPENAI_BASE), groq_model
    if OPENAI_API_KEY:
        return OpenAI(api_key=OPENAI_API_KEY), "whisper-1"

    raise RuntimeError(
        "Нет ключа для распознавания: задайте GROQ_API_KEY (бесплатный tier на console.groq.com) "
        "или OPENAI_API_KEY."
    )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Пришлите или <b>перешлите</b> сюда голосовое, аудио или "
        "<b>видеосообщение (кружок)</b> — пришлю расшифровку речи в текст.\n\n"
        "Поддерживаются пересылки из любых чатов.",
        parse_mode="HTML",
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Команды:\n"
        "/start — кратко о боте\n"
        "/help — эта справка\n\n"
        "Отправьте голосовое (🎤), аудио или видеосообщение «кружок» — можно переслать из другого чата."
    )


def _suffix_for_transcription(update: Update) -> str:
    msg = update.effective_message
    if msg.voice:
        return ".ogg"
    if msg.video_note:
        return ".mp4"
    if msg.audio and msg.audio.file_name:
        return Path(msg.audio.file_name).suffix or ".audio"
    if msg.audio:
        return ".mp3"
    return ".bin"


async def transcribe_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return

    bot = context.bot
    file_id: str | None = None
    if msg.voice:
        file_id = msg.voice.file_id
    elif msg.audio:
        file_id = msg.audio.file_id
    elif msg.video_note:
        file_id = msg.video_note.file_id

    if not file_id:
        await msg.reply_text(
            "Пришлите голосовое, аудио или видеосообщение-кружок (можно переслать)."
        )
        return

    status = await msg.reply_text("Слушаю и расшифровываю…")

    tg_file = await bot.get_file(file_id)
    if tg_file.file_size and tg_file.file_size > MAX_WHISPER_BYTES:
        await status.edit_text(
            "Файл слишком большой для расшифровки (лимит ~25 МБ). "
            "Отправьте более короткое сообщение."
        )
        return

    suffix = _suffix_for_transcription(update)
    tmp_path: Path | None = None
    derived_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        await tg_file.download_to_drive(custom_path=str(tmp_path))

        path_for_stt = tmp_path
        # Имя файла в multipart — у Groq/OpenAI по нему определяют формат
        if msg.video_note:
            upload_name = "video_note.mp4"
            mp3_sidecar = tmp_path.with_suffix(".audio.mp3")
            extracted = await asyncio.to_thread(_extract_audio_mp3_from_video, tmp_path, mp3_sidecar)
            if extracted:
                path_for_stt = mp3_sidecar
                derived_path = mp3_sidecar
                upload_name = "video_note.mp3"
        elif msg.voice:
            upload_name = "voice.ogg"
        elif msg.audio:
            upload_name = (msg.audio.file_name and Path(msg.audio.file_name).name) or f"audio{suffix}"
        else:
            upload_name = f"media{suffix}"

        def _whisper() -> str:
            client, model = _stt_client_and_model()
            with open(path_for_stt, "rb") as audio_f:
                tr = client.audio.transcriptions.create(
                    model=model,
                    file=(upload_name, audio_f),
                    response_format="text",
                )
            if isinstance(tr, str):
                return tr.strip()
            return str(tr).strip()

        text = await asyncio.to_thread(_whisper)
        if not text:
            hint = ""
            if msg.video_note:
                hint = " Для кружков проверьте, что в записи есть речь (не только шум/музыка)."
            await status.edit_text("Не удалось распознать речь (пустой результат)." + hint)
            return
        if len(text) > 4000:
            text = text[:3997] + "…"
        await status.edit_text(text)
    except RuntimeError as e:
        logger.error("Config error: %s", e)
        await status.edit_text(
            "Ошибка настройки: задайте GROQ_API_KEY (Groq, есть бесплатный лимит) "
            "или OPENAI_API_KEY. Подробности в консоли при запуске бота."
        )
    except Exception as e:
        logger.exception("Transcription failed")
        await status.edit_text(f"Ошибка расшифровки: {e!s}")
    finally:
        for p in (derived_path, tmp_path):
            if p and p.exists():
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise SystemExit(
            "Не найден TELEGRAM_BOT_TOKEN.\n"
            f"Создайте файл «{_ROOT / '.env'}» (лучше скопировать .env.example → .env) "
            "и впишите TELEGRAM_BOT_TOKEN=... и ключ распознавания: GROQ_API_KEY и/или OPENAI_API_KEY.\n"
            "Затем снова запустите: python bot.py"
        )
    try:
        _, stt_model = _stt_client_and_model()
    except RuntimeError as e:
        raise SystemExit(str(e)) from e
    logger.info("Распознавание речи, модель API: %s", stt_model)

    app = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .concurrent_updates(True)
        # Медленный или нестабильный канал до api.telegram.org — чуть дольше ждём ответ
        .connect_timeout(45.0)
        .read_timeout(45.0)
        .write_timeout(45.0)
        .get_updates_connect_timeout(45.0)
        .get_updates_read_timeout(45.0)
        .get_updates_write_timeout(45.0)
        .build()
    )

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(
        MessageHandler(
            filters.VOICE | filters.AUDIO | filters.VIDEO_NOTE,
            transcribe_message,
        )
    )

    logger.info("Бот запущен")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
