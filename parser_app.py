# -*- coding: utf-8 -*-
"""
parser_app.py — Telegram-бот для разбора объявлений av.by и Kufar.

Вся работа идёт в чате с ботом:
  * пользователь присылает ссылку на объявление;
  * бот присылает карточку с характеристиками и ценами;
  * бот отправляет фотографии объявления (альбомами) и файл characteristics.md;
  * анализ коррозии/повреждений на фото (модель car_rust_hitl.pt);
  * на диске постоянно хранятся только объявления из избранного.

Структура на диске:

    parsed_cars/          ← только избранное
    └── Ford Fusion I · Рестайлинг/
    .cache/temp_listings/ ← временный разбор
        ├── .advert_id
        ├── characteristics.md
        ├── photo_01.avif
        └── ...

Корень parsed_cars выбирается ключом --photo-storage:
    permanent — parsed_cars/ в папке проекта (по умолчанию)
    cache     — .cache/parsed_cars/
    temp      — временная папка ОС

Настройки читаются из .env рядом со скриптом (см. .env.example):
токен бота, лимиты фото, таймауты и т.п. Переменные настоящего окружения
важнее значений из файла.

Запуск:
    python parser_app.py              # запуск бота (long polling)
    python parser_app.py --once       # обработать накопившиеся сообщения и выйти
    python parser_app.py --selftest   # офлайн-проверка
"""

import os
import re
import sys
import json
import time
import html
import shutil
import hashlib
import argparse
import mimetypes
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from urllib.parse import urlparse

import requests

from bs4 import BeautifulSoup

from bot_favorites import (
    favorite_add,
    favorite_get,
    favorite_has,
    favorite_remove,
    favorites_for_chat,
    listing_uid,
)
from damage_analysis import (
    analyze_car_photos,
    damage_block_html,
    model_path as damage_model_path,
    render_annotated_photos,
)
from catboost_insight import insight_html, predict_price_insight
from listing_verdict import generate_listing_verdict, verdict_block_html
from bot_logging import get_logger, setup_logging
from listing_msg_store import (
    get_listing_msg_ids,
    register_reply_target,
    save_listing_msg_ids,
    uid_for_message,
)
from listing_qa import answer_listing_question
from kufar_listing import is_kufar_url, kufar_id_from_url, parse_kufar_html
from listing_storage import (
    cleanup_stale_temp,
    delete_listing_folder,
    favorites_root,
    get_registry_entry,
    move_listing_to_favorites,
    prepare_temp_listing_dir,
    register_listing,
    remove_registry_entry,
    resolve_listing_dir,
    temp_root,
)

try:  # для av.by — клиент, умеющий подделывать TLS-отпечаток Chrome
    from curl_cffi import requests as avby_requests
    HAS_CURL_CFFI = True
except ImportError:  # запасной вариант
    avby_requests = None
    HAS_CURL_CFFI = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ============================================================
#  НАСТРОЙКИ
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

ENV_FILENAME = ".env"
ENV_LOADED = []
STORAGE_CHOICES = ("permanent", "cache", "temp")

TOKEN_VARIABLES = ("TG_bot_api", "TG_BOT_API", "TELEGRAM_BOT_TOKEN", "BOT_TOKEN")
TOKEN_PATTERN = re.compile(r"^\d{6,}:[A-Za-z0-9_-]{20,}$")


def parse_env_file(path: str) -> dict:
    """Читает KEY=VALUE из .env: комментарии, кавычки и export поддерживаются."""
    values = {}
    if not os.path.exists(path):
        return values
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                # хвостовой комментарий вида "значение  # пояснение"
                value = re.sub(r"\s+#.*$", "", value).strip()
                if key:
                    values[key] = value
    except OSError as exc:
        print(f"[WARN] не удалось прочитать {ENV_FILENAME}: {exc}", flush=True)
    return values


def load_env(path: str = None) -> dict:
    """Подхватывает .env, не перекрывая переменные настоящего окружения."""
    path = path or os.path.join(BASE_DIR, ENV_FILENAME)
    values = parse_env_file(path)
    for key, value in values.items():
        if key in os.environ:
            continue
        os.environ[key] = value
        ENV_LOADED.append(key)
    return values


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def env_int(name: str, default: int) -> int:
    try:
        return int(env_str(name, str(default)))
    except ValueError:
        print(f"[WARN] {name} должно быть целым числом, беру {default}", flush=True)
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(env_str(name, str(default)))
    except ValueError:
        print(f"[WARN] {name} должно быть числом, беру {default}", flush=True)
        return default


def env_bool(name: str, default: bool) -> bool:
    value = env_str(name, "1" if default else "0").strip().lower()
    return value in ("1", "true", "yes", "on", "да")


def resolve_storage(value: str) -> str:
    """Проверяет режим хранения из .env, иначе возвращает permanent."""
    value = (value or "").strip().lower()
    if value in STORAGE_CHOICES:
        return value
    print(f"[WARN] режим хранения '{value}' неизвестен, беру permanent", flush=True)
    return "permanent"


load_env()

from llm_env import apply_llm_env_aliases

apply_llm_env_aliases()

REQUEST_TIMEOUT = env_int("AVBY_REQUEST_TIMEOUT", 20)
REQUEST_RETRIES = env_int("AVBY_REQUEST_RETRIES", 2)
USD_FALLBACK = env_float("AVBY_USD_FALLBACK", 2.81)
NBRB_URL = env_str("AVBY_NBRB_URL", "https://api.nbrb.by/exrates/rates/431")
VERIFY_SSL = env_bool("AVBY_VERIFY_SSL", False)
IMPERSONATE_BROWSER = env_str("AVBY_IMPERSONATE", "chrome120")
IMPERSONATE = {"impersonate": IMPERSONATE_BROWSER} if HAS_CURL_CFFI else {}

# Куда складывать результат
PHOTO_STORAGE = resolve_storage(env_str("AVBY_PHOTO_STORAGE", "permanent"))
PARSED_DIR_PERMANENT = env_str("AVBY_PARSED_DIR", "parsed_cars")
PARSED_DIR_CACHE = env_str("AVBY_PARSED_DIR_CACHE", os.path.join(".cache", "parsed_cars"))
REPORT_FILENAME = env_str("AVBY_REPORT_FILENAME", "characteristics.md")
AD_ID_FILENAME = ".advert_id"

# Разбор ссылки и сохранённые карточки для кнопок бота
PROFILE_FILENAME = ".profile.json"
DAMAGE_CONFIDENCE = env_float("DAMAGE_CONFIDENCE", 0.10)
DAMAGE_MIN_CONF = env_float("DAMAGE_MIN_CONF", 0.12)
DAMAGE_IMGSZ = env_int("DAMAGE_IMGSZ", 960)
DAMAGE_MAX_PHOTOS = env_int("DAMAGE_MAX_PHOTOS", 12)
DAMAGE_HSV_THRESHOLD = env_float("DAMAGE_HSV_THRESHOLD", 0.012)
DAMAGE_USE_HEURISTIC = env_bool("DAMAGE_USE_HEURISTIC", False)
DAMAGE_SKIP_INTERIOR = env_bool("DAMAGE_SKIP_INTERIOR", True)
DAMAGE_BACKEND = env_str("DAMAGE_BACKEND", "glm").strip().lower()
DAMAGE_GLM_TIMEOUT = env_int("DAMAGE_LLM_BOX_TIMEOUT", 130)
DAMAGE_MODEL = env_str("DAMAGE_MODEL_PATH", "car_rust_hitl.pt")
DAMAGE_ENABLED = env_bool("DAMAGE_ANALYSIS_ENABLED", True)
LISTING_VERDICT_ENABLED = env_bool("LISTING_VERDICT_ENABLED", True)
TEMP_LISTINGS_DIR = env_str("BOT_TEMP_LISTINGS", os.path.join(".cache", "temp_listings"))
LISTING_REGISTRY_FILE = env_str("BOT_LISTING_REGISTRY", os.path.join(".cache", "listing_registry.json"))
LISTING_MSGS_FILE = env_str("BOT_LISTING_MSGS", os.path.join(".cache", "listing_msgs.json"))
TEMP_LISTING_TTL_HOURS = env_int("BOT_TEMP_LISTING_TTL_HOURS", 48)
AD_ID_FILENAME = ".advert_id"

LINK_REVIEWS = env_str("AVBY_LINK_REVIEWS", "https://av.by/auto/{brand_slug}-{model_slug}/reviews")
LINK_USER_REVIEWS = env_str("AVBY_LINK_USER_REVIEWS",
                            "https://av.by/auto/{brand_slug}-{model_slug}/reviews#reviews")

# Фото
MAX_PHOTOS = env_int("AVBY_MAX_PHOTOS", 40)
MIN_PHOTO_SIZE = env_int("AVBY_MIN_PHOTO_KB", 25) * 1024
MAX_PHOTO_SIZE = env_int("AVBY_MAX_PHOTO_MB", 15) * 1024 * 1024
PHOTO_TIMEOUT = env_int("AVBY_PHOTO_TIMEOUT", 30)
PHOTO_WORKERS = env_int("AVBY_PHOTO_WORKERS", 6)

# Telegram
TG_API_TIMEOUT = env_int("TG_API_TIMEOUT", 90)
TG_CONNECT_TIMEOUT = env_int("TG_CONNECT_TIMEOUT", 30)
TG_REQUEST_RETRIES = env_int("TG_REQUEST_RETRIES", 3)
TG_POLL_TIMEOUT = env_int("TG_POLL_TIMEOUT", 25)
TG_PHOTO_GROUP = env_int("TG_PHOTO_GROUP", 10)
TG_LOCK_PORT = env_int("TG_LOCK_PORT", 48731)
TG_MESSAGE_LIMIT = 4096
TG_SEND_LIMIT = 3800            # запас под HTML-теги при разбиении
TG_PHOTO_CAPTION = 1024         # лимит подписи к фото в Telegram
DESCRIPTION_LIMIT = 700         # сколько текста объявления показывать в карточке

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".avif", ".gif", ".bmp")
UPLOADABLE_AS_PHOTO = (".jpg", ".jpeg", ".png")

BODY_TYPES = (
    "седан", "универсал", "купе", "лифтбек", "хэтчбек", "минивэн", "внедорожник",
    "кроссовер", "пикап", "кабриолет", "родстер", "микроавтобус", "фургон",
    "лимузин", "другой",
)
DRIVE_TYPES = ("передний привод", "задний привод", "полный привод")
COLOR_TYPES = ("белый", "черный", "чёрный", "серый", "синий", "красный", "серебристый", "другой")
GEARBOX_TYPES = ("механика", "автомат", "робот", "вариатор", "dsg")

DESCRIPTION_SELECTORS = (
    ("div", "card__comment-text"),
    ("div", "card__comment"),
    ("div", "card__seller-comment"),
)

THUMBNAIL_MARKERS = ("thumb", "preview", "_s.", "_xs.", "_m.", "thumbnail", "/s/", "/xs/")
AD_PHOTO_PREFIXES = ("avcdn.av.by/advert", "rms.kufar.by")

INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
MAX_FOLDER_NAME = 80
URL_PATTERN = re.compile(r"https?://[^\s]+")
AVBY_URL_RE = re.compile(r"https?://(?:cars\.)?av\.by/", re.I)
KUFAR_URL_RE = re.compile(
    r"https?://(?:auto\.|www\.)?kufar\.by/(?:vi(?:/[a-z0-9_-]+)?|item)/\d+",
    re.I,
)
FAVORITES_FILE = env_str("BOT_FAVORITES_FILE", os.path.join(".cache", "favorites.json"))

SOURCE_META = {
    "avby": {"title": "av.by", "emoji": "🅰️", "open": "Открыть на av.by"},
    "kufar": {"title": "Kufar", "emoji": "🟡", "open": "Открыть на Kufar"},
}

_http_session = None
_dir_cache = {}
_instance_socket = None
_seen_updates = set()


# ============================================================
#  ЛОГ (только технические сообщения, данные идут в бота)
# ============================================================
def log(msg: str = ""):
    print(msg, flush=True)


def warn(msg: str):
    print(f"[WARN] {msg}", flush=True)


def error(msg: str):
    print(f"[ERROR] {msg}", flush=True)


def settings_source() -> str:
    env_file = os.path.join(BASE_DIR, ENV_FILENAME)
    if not os.path.exists(env_file):
        return "файла .env нет, значения по умолчанию"
    if not ENV_LOADED:
        return f"{ENV_FILENAME} найден, все переменные заданы в окружении"
    return f"{ENV_FILENAME}: подхвачено {len(ENV_LOADED)} переменных"


# ============================================================
#  TELEGRAM API
# ============================================================
class TelegramError(RuntimeError):
    """Ответ Telegram с ok=false."""


def bot_token() -> str:
    for name in TOKEN_VARIABLES:
        value = os.environ.get(name)
        if value:
            return value.strip()
    return ""


def tg_call(method: str, payload: dict = None, files: dict = None, timeout: int = None) -> dict:
    """Вызов метода Bot API. Возвращает result, при ошибке бросает TelegramError."""
    token = bot_token()
    if not token:
        raise TelegramError("не задан токен бота (переменная TG_bot_api в .env)")

    url = f"https://api.telegram.org/bot{token}/{method}"
    read = timeout or TG_API_TIMEOUT
    if files and method in ("sendPhoto", "sendMediaGroup", "sendDocument"):
        read = max(read, env_int("TG_UPLOAD_TIMEOUT", 120))
    req_timeout = (TG_CONNECT_TIMEOUT, read)

    last_err = None
    for attempt in range(TG_REQUEST_RETRIES):
        try:
            response = requests.post(
                url,
                data=payload or {},
                files=files,
                timeout=req_timeout,
            )
        except requests.RequestException as exc:
            last_err = exc
            if attempt + 1 < TG_REQUEST_RETRIES:
                warn(f"{method}: сеть ({exc}), повтор {attempt + 2}/{TG_REQUEST_RETRIES}")
                time.sleep(1.5 * (attempt + 1))
                continue
            raise TelegramError(f"{method}: сеть — {exc}") from exc
        try:
            data = response.json()
        except ValueError:
            raise TelegramError(f"{method}: некорректный ответ Telegram (HTTP {response.status_code})")
        if not data.get("ok"):
            description = data.get("description") or f"HTTP {response.status_code}"
            raise TelegramError(f"{method}: {description}")
        return data.get("result")
    raise TelegramError(f"{method}: сеть — {last_err}")


def send_message(chat_id, text: str, reply_markup: dict = None, reply_to: int = None) -> dict:
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    if reply_to:
        payload["reply_to_message_id"] = reply_to
    return tg_call("sendMessage", payload)


def edit_message(chat_id, message_id: int, text: str, reply_markup: dict = None) -> bool:
    payload = {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    try:
        tg_call("editMessageText", payload)
        return True
    except TelegramError as exc:
        # "message is not modified" — не ошибка, остальное логируем
        if "not modified" not in str(exc).lower():
            warn(f"не удалось обновить сообщение: {exc}")
        return False


def edit_message_caption(chat_id, message_id: int, caption: str, reply_markup: dict = None) -> bool:
    payload = {
        "chat_id": chat_id,
        "message_id": message_id,
        "caption": caption,
        "parse_mode": "HTML",
    }
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    try:
        tg_call("editMessageCaption", payload)
        return True
    except TelegramError as exc:
        if "not modified" not in str(exc).lower():
            warn(f"не удалось обновить подпись: {exc}")
        return False


def delete_message(chat_id, message_id: int):
    try:
        tg_call("deleteMessage", {"chat_id": chat_id, "message_id": message_id}, timeout=20)
    except TelegramError:
        pass


def send_typing(chat_id):
    try:
        tg_call("sendChatAction", {"chat_id": chat_id, "action": "upload_photo"})
    except (TelegramError, requests.RequestException):
        pass


def split_text(text: str, limit: int = TG_SEND_LIMIT) -> list:
    """Режет длинный текст по строкам, не разрывая HTML-теги в середине строки."""
    if len(text) <= limit:
        return [text]

    chunks = []
    current = ""
    for line in text.split("\n"):
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            if current:
                chunks.append(current)
            # отдельная строка длиннее лимита — режем жёстко
            while len(line) > limit:
                chunks.append(line[:limit])
                line = line[limit:]
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def send_long_message(chat_id, text: str, reply_markup: dict = None, reply_to: int = None):
    """Отправляет текст, разбивая его на допустимые по длине части."""
    chunks = split_text(text)
    last = len(chunks) - 1
    for index, chunk in enumerate(chunks):
        if len(chunks) > 1:
            chunk = f"{chunk}\n\n<i>часть {index + 1} из {len(chunks)}</i>"
        send_message(
            chat_id,
            chunk,
            reply_markup=reply_markup if index == last else None,
            reply_to=reply_to if index == 0 else None,
        )


def url_keyboard(url: str) -> dict:
    return {"inline_keyboard": [[{"text": "🔗 Открыть на av.by", "url": url}]]}


def back_keyboard(uid: str) -> dict:
    return {"inline_keyboard": [[{"text": "⬅️ Назад к карточке", "callback_data": f"bk:{uid}"}]]}


# Кнопки постоянной клавиатуры внизу чата (текст должен совпадать в handle_message)
BTN_HOME = "🏠 Главная"
BTN_HELP = "ℹ️ Помощь"
BTN_FAVORITES = "⭐ Избранное"
BTN_LINK_EXAMPLE = "📎 Пример ссылки"


def main_reply_keyboard() -> dict:
    return {
        "keyboard": [
            [{"text": BTN_LINK_EXAMPLE}, {"text": BTN_FAVORITES}],
            [{"text": BTN_HELP}, {"text": BTN_HOME}],
        ],
        "resize_keyboard": True,
        "is_persistent": True,
        "input_field_placeholder": "Ссылка на объявление av.by или Kufar…",
    }


def setup_bot_menu() -> bool:
    """Команды в меню «/» и кнопка меню рядом со полем ввода. Сбой сети не валит запуск."""
    menu_timeout = max(25, TG_API_TIMEOUT)
    steps = (
        (
            "setMyCommands",
            {
                "commands": json.dumps([
                    {"command": "start", "description": "Главная и клавиатура"},
                    {"command": "help", "description": "Как пользоваться ботом"},
                    {"command": "favorites", "description": "Избранные объявления"},
                ], ensure_ascii=False),
            },
        ),
        (
            "setChatMenuButton",
            {"menu_button": json.dumps({"type": "commands"})},
        ),
    )
    for method, payload in steps:
        for attempt in range(3):
            try:
                tg_call(method, payload, timeout=menu_timeout)
                break
            except TelegramError as exc:
                warn(f"{method}: {exc}")
                if attempt == 2:
                    return False
                time.sleep(2.0 + attempt)
            except requests.RequestException as exc:
                warn(f"{method}: сеть ({exc})")
                if attempt == 2:
                    return False
                time.sleep(2.0 + attempt)
    return True


def send_with_menu(chat_id, text: str, reply_markup: dict = None, **kwargs):
    """Ответ с сохранением постоянной клавиатуры (не для inline-карточек)."""
    if reply_markup is None:
        reply_markup = main_reply_keyboard()
    return send_message(chat_id, text, reply_markup=reply_markup, **kwargs)


def menu_action(text: str) -> str | None:
    """Текст кнопки клавиатуры → действие (start|help|favorites|examples)."""
    normalized = (text or "").strip()
    if normalized in (BTN_HOME, "/start"):
        return "start"
    if normalized in (BTN_HELP, "/help"):
        return "help"
    if normalized in (BTN_FAVORITES, "/favorites"):
        return "favorites"
    if normalized == BTN_LINK_EXAMPLE:
        return "examples"
    return None


LINK_EXAMPLES_TEXT = (
    "📎 <b>Примеры ссылок</b>\n\n"
    "Скопируйте и отправьте одной строкой:\n\n"
    "<code>https://cars.av.by/ford/fusion/138094788</code>\n\n"
    "<code>https://auto.kufar.by/vi/cars/1096651467</code>\n\n"
    "Можно несколько ссылок в одном сообщении."
)


TRAILING_JUNK = ").,;:!?\"'»"


def clean_url(url: str) -> str:
    """Убирает кавычки и знаки препинания, прилипшие к ссылке в сообщении."""
    url = url.strip().strip("<>\"'")
    while url and url[-1] in TRAILING_JUNK and url.count("(") == 0:
        url = url[:-1]
    return url


# ============================================================
#  ФОТО ДЛЯ ОТПРАВКИ
# ============================================================
def chunk_list(items: list, size: int) -> list:
    """Делит список на группы по size элементов (альбом Telegram — до 10)."""
    size = max(1, size)
    return [items[index:index + size] for index in range(0, len(items), size)]


def photo_supported(path: str) -> bool:
    """Telegram принимает как фото только jpeg и png."""
    return os.path.splitext(path)[1].lower() in UPLOADABLE_AS_PHOTO


def _file_nonempty(path: str) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _read_upload_bytes(path: str) -> bytes | None:
    """Читает файл для Telegram multipart (повторы tg_call не обнуляют поток)."""
    if not _file_nonempty(path):
        return None
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None


def prepare_for_upload(path: str, tmp_dir: str) -> str | None:
    """Готовит файл к отправке: avif/webp и .jpg с AVIF внутри → jpeg."""
    if not _file_nonempty(path):
        warn(f"пропуск пустого файла: {os.path.basename(path)}")
        return None
    if not HAS_PIL:
        return path if photo_supported(path) else path
    try:
        with Image.open(path) as image:
            image.load()
            fmt = (image.format or "").upper()
            if photo_supported(path) and fmt in ("JPEG", "JPG", "PNG"):
                return path
            image = image.convert("RGB")
            target = os.path.join(
                tmp_dir,
                f"{os.path.splitext(os.path.basename(path))[0]}.jpg",
            )
            image.save(target, "JPEG", quality=88)
            if not _file_nonempty(target):
                raise ValueError("пустой jpeg после конвертации")
            return target
    except Exception as exc:
        warn(f"не удалось подготовить {os.path.basename(path)}: {exc}")
        return path if _file_nonempty(path) else None


def _mime_of(path: str) -> str:
    return mimetypes.guess_type(path)[0] or "application/octet-stream"


def send_photo(chat_id, path: str, caption: str = None, reply_markup: dict = None) -> bool:
    """Отправляет один снимок. Если Telegram не принял как фото — отправляет файлом."""
    payload = {"chat_id": chat_id}
    if caption:
        payload["caption"] = caption
        payload["parse_mode"] = "HTML"
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    blob = _read_upload_bytes(path)
    if not blob:
        warn(f"sendPhoto: пустой или недоступный файл {os.path.basename(path)}")
        return False
    name = os.path.basename(path)
    mime = _mime_of(path)
    try:
        tg_call(
            "sendPhoto",
            payload,
            files={"photo": (name, blob, mime)},
        )
        return True
    except TelegramError as exc:
        warn(f"sendPhoto не удался ({exc}), пробую отправить файлом")
    try:
        tg_call(
            "sendDocument",
            {"chat_id": chat_id},
            files={"document": (name, blob, mime)},
        )
        return True
    except TelegramError as exc:
        warn(f"не удалось отправить {name}: {exc}")
        return False


def send_media_group(chat_id, paths: list, caption: str = None) -> bool:
    """Отправляет альбом из 2–10 снимков; подпись только у первого снимка."""
    blobs: list[tuple[str, bytes, str]] = []
    for path in paths:
        blob = _read_upload_bytes(path)
        if not blob:
            warn(f"sendMediaGroup: пропуск пустого {os.path.basename(path)}")
            continue
        blobs.append((os.path.basename(path), blob, _mime_of(path)))
    if len(blobs) < 2:
        return False
    media = []
    files = {}
    for index, (name, blob, mime) in enumerate(blobs):
        key = f"photo_{index}"
        files[key] = (name, blob, mime)
        item = {"type": "photo", "media": f"attach://{key}"}
        if index == 0 and caption:
            item["caption"] = caption
            item["parse_mode"] = "HTML"
        media.append(item)
    try:
        tg_call(
            "sendMediaGroup",
            {"chat_id": chat_id, "media": json.dumps(media)},
            files=files,
        )
        return True
    except TelegramError as exc:
        warn(f"sendMediaGroup не удался ({exc}), отправляю по одному")
        return False


def send_photos(chat_id, paths: list):
    """Отправляет фотографии объявления альбомами, конвертируя неподдерживаемые форматы."""
    if not paths:
        return

    tmp_dir = tempfile.mkdtemp(prefix="tg_upload_")
    try:
        prepared = []
        for path in paths:
            ready = prepare_for_upload(path, tmp_dir)
            if ready:
                prepared.append(ready)

        for group in chunk_list(prepared, TG_PHOTO_GROUP):
            if len(group) == 1:
                send_photo(chat_id, group[0])
            else:
                ok = send_media_group(chat_id, group)
                if not ok:  # альбом не прошёл — отправляем поштучно
                    for path in group:
                        send_photo(chat_id, path)
            time.sleep(0.4)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
#  HTTP ДЛЯ AV.BY
# ============================================================
def get_session():
    """Одна сессия на процесс: переиспользует соединения и куки."""
    global _http_session
    if _http_session is None:
        _http_session = avby_requests.Session() if HAS_CURL_CFFI else requests.Session()
    return _http_session


def http_request_headers(url: str) -> dict:
    headers = {"Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8"}
    lower = (url or "").lower()
    if "kufar.by" in lower:
        headers["Referer"] = "https://auto.kufar.by/"
    elif "av.by" in lower or "avcdn" in lower:
        headers["Referer"] = "https://cars.av.by/"
    return headers


def http_get(url: str, timeout: int = REQUEST_TIMEOUT, stream: bool = False):
    """GET с повторами. Возвращает ответ или бросает последнюю ошибку."""
    last_error = None
    for attempt in range(REQUEST_RETRIES + 1):
        try:
            return get_session().get(
                url,
                headers=http_request_headers(url),
                timeout=timeout,
                verify=VERIFY_SSL,
                stream=stream,
                **IMPERSONATE,
            )
        except Exception as exc:
            last_error = exc
            if attempt < REQUEST_RETRIES:
                time.sleep(1.0 + attempt)
    raise last_error


def fetch_soup(url: str):
    """Скачивает страницу и возвращает (soup, ошибка)."""
    try:
        response = http_get(url)
    except Exception as exc:
        return None, f"сеть недоступна: {exc}"
    if response.status_code != 200:
        return None, f"HTTP {response.status_code} — объявление снято или ссылка неверна"
    return BeautifulSoup(response.text, "lxml"), None


# ============================================================
#  КУРС USD
# ============================================================
usd_rate_cache = None


def get_usd_rate(force: bool = False) -> float:
    """Курс доллара НБРБ. Кэшируется на один запуск."""
    global usd_rate_cache
    if usd_rate_cache is not None and not force:
        return usd_rate_cache
    try:
        response = http_get(NBRB_URL, timeout=5)
        rate = float(response.json()["Cur_OfficialRate"])
    except Exception as exc:
        warn(f"курс НБРБ недоступен ({exc}), беру {USD_FALLBACK}")
        rate = USD_FALLBACK
    usd_rate_cache = rate
    return rate


# ============================================================
#  ПАРСИНГ
# ============================================================
def _block_text(soup, tag: str, class_name: str) -> str:
    block = soup.find(tag, class_=class_name)
    return block.get_text(" ", strip=True).lower() if block else ""


def _find_option(text: str, options):
    for option in options:
        if option in text:
            return option
    return None


def parse_breadcrumb(soup):
    """Марка / модель / поколение из хлебных крошек."""
    brand = model = generation = None
    breadcrumb = soup.find("div", class_="breadcrumb")
    if not breadcrumb:
        return brand, model, generation
    items = breadcrumb.find_all("span", class_="link-text")
    if len(items) >= 2:
        brand = items[1].get_text(strip=True)
    if len(items) >= 3:
        model = items[2].get_text(strip=True)
    if len(items) >= 4:
        generation = items[3].get_text(strip=True)
    return brand, model, generation


def parse_characteristics_block(soup) -> dict:
    """Характеристики из card__params / card__description / card__modification."""
    result = {
        "year": None, "gearbox": None, "engine_volume": None, "engine_type": None,
        "mileage": None, "body": None, "drive": None, "color": None,
        "power_hp": None, "fuel_consumption": None,
    }

    params = _block_text(soup, "div", "card__params")
    if params:
        match = re.search(r"(\d{4})\s*г", params)
        if match:
            result["year"] = int(match.group(1))
        match = re.search(r"(\d[.,]\d)\s*л", params)
        if match:
            result["engine_volume"] = float(match.group(1).replace(",", "."))
        match = re.search(r"(\d[\d\s\u00a0]*)\s*км", params)
        if match:
            result["mileage"] = int(re.sub(r"[\s\u00a0]", "", match.group(1)))
        result["gearbox"] = _find_option(params, GEARBOX_TYPES)
        if "бензин" in params:
            result["engine_type"] = "бензин"
        if "дизель" in params:
            result["engine_type"] = "дизель"
        if "гибрид" in params:
            result["engine_type"] = "гибрид"

    description = _block_text(soup, "div", "card__description")
    if description:
        result["body"] = _find_option(description, BODY_TYPES)
        result["drive"] = _find_option(description, DRIVE_TYPES)
        result["color"] = _find_option(description, COLOR_TYPES)

    modification = _block_text(soup, "div", "card__modification")
    if modification:
        match = re.search(r"(\d+)\s*л\.\s*с", modification)
        if match:
            result["power_hp"] = int(match.group(1))
        match = re.search(r"расход\s*(\d+[.,]\d+|\d+)", modification)
        if match:
            result["fuel_consumption"] = float(match.group(1).replace(",", "."))

    return result


def parse_jsonld(soup) -> dict:
    """Запасной источник: микроразметка schema.org на странице."""
    tag = soup.find("script", type="application/ld+json")
    if not tag:
        return {}
    raw = tag.string or tag.get_text() or ""
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if isinstance(payload, list):
        payload = payload[0] if payload else {}
    if not isinstance(payload, dict):
        return {}

    result = {}
    for prop in payload.get("additionalProperty") or []:
        if not isinstance(prop, dict):
            continue
        name = str(prop.get("name") or "").strip().lower()
        value = str(prop.get("value") or "").strip().lower()
        if not value:
            continue
        if name.startswith("год"):
            match = re.search(r"(\d{4})", value)
            if match:
                result["year"] = int(match.group(1))
        elif name.startswith("объ"):
            match = re.search(r"(\d[.,]\d)", value)
            if match:
                result["engine_volume"] = float(match.group(1).replace(",", "."))
        elif "двигател" in name:
            result["engine_type"] = value
        elif "коробк" in name:
            result["gearbox"] = value
        elif "кузов" in name:
            result["body"] = value

    offers = payload.get("offers") or {}
    if isinstance(offers, dict) and offers.get("price"):
        try:
            result["price_byn"] = float(offers["price"])
        except (TypeError, ValueError):
            pass
    brand = payload.get("brand")
    if isinstance(brand, str) and brand.strip():
        result["brand"] = brand.strip()
    return result


def parse_price_usd(soup):
    """Цена объявления: (BYN, USD по курсу НБРБ)."""
    tag = soup.find("button", class_="card__price-button")
    if not tag:
        return None, None
    text = tag.get_text(" ", strip=True)
    match = re.search(r"([\d\s\u00a0]+)", text)
    if not match:
        return None, None
    try:
        price_byn = int(re.sub(r"[\s\u00a0]", "", match.group(1)))
    except ValueError:
        return None, None
    return price_byn, int(price_byn / get_usd_rate())


def parse_market_price(soup):
    """Средняя цена по рынку, уже в долларах."""
    block = soup.find("div", class_="featured__price-value")
    if not block:
        return None
    text = block.get_text(" ", strip=True)
    match = re.search(r"([\d\s\u00a0]+)\s*\$", text)
    if not match:
        return None
    try:
        return int(re.sub(r"[\s\u00a0]", "", match.group(1)))
    except ValueError:
        return None


def parse_description(soup) -> str:
    """Текст объявления. На новых страницах av.by его может не быть в HTML."""
    for tag, class_name in DESCRIPTION_SELECTORS:
        block = soup.find(tag, class_=class_name)
        if block:
            text = block.get_text(" ", strip=True)
            if text:
                return text
    return ""


def is_thumbnail(url: str) -> bool:
    lower = url.lower()
    return any(marker in lower for marker in THUMBNAIL_MARKERS)


def _absolute(url: str) -> str:
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        return "https://cars.av.by" + url
    return url


def _photo_key(url: str) -> str:
    name = os.path.splitext(os.path.basename(urlparse(url).path))[0]
    return name.lower() or url


def _photo_rank(url: str) -> int:
    lower = url.lower()
    if "advertbig" in lower:
        return 3
    if "advertmedium" in lower:
        return 2
    if "/advert" in lower:
        return 1
    return 0


def _iter_photo_sources(soup):
    for tag, class_name in (
        ("div", "gallery"), ("div", "card__gallery"),
        ("div", "gallery__list"), ("ul", "gallery__thumbnails"),
    ):
        block = soup.find(tag, class_=class_name)
        if not block:
            continue
        for img in block.find_all("img"):
            src = img.get("data-src") or img.get("data-original") or ""
            if not src:
                srcset = img.get("srcset") or ""
                if srcset:
                    src = srcset.split(",")[0].strip().split(" ")[0]
            if not src:
                src = img.get("src") or ""
            if src:
                yield src


def collect_photos(soup) -> list:
    """Фото объявления: только из его галереи, без чужих превью с рекомендаций."""
    chosen = {}
    order = []

    for raw in _iter_photo_sources(soup):
        if not raw or raw.startswith("data:"):
            continue
        url = _absolute(raw)
        if is_thumbnail(url):
            continue
        key = _photo_key(url)
        if key not in chosen:
            chosen[key] = url
            order.append(key)
        elif _photo_rank(url) > _photo_rank(chosen[key]):
            chosen[key] = url

    if order:
        return [chosen[key] for key in order][:MAX_PHOTOS]

    if soup.find("div", class_="gallery__empty") or "неактивно" in soup.get_text(" ", strip=True)[:2000].lower():
        return []

    photos, seen = [], set()
    for img in soup.find_all("img"):
        url = _absolute(img.get("data-src") or img.get("src") or "")
        if not url or url.startswith("data:") or is_thumbnail(url):
            continue
        if not any(prefix in url for prefix in AD_PHOTO_PREFIXES):
            continue
        key = _photo_key(url)
        if key not in seen:
            seen.add(key)
            photos.append(url)
    return photos[:MAX_PHOTOS]


# ============================================================
#  ПАПКИ АВТОМОБИЛЕЙ
# ============================================================
def safe_name(text: str, max_len: int = MAX_FOLDER_NAME) -> str:
    """Имя папки без символов, запрещённых в Windows."""
    text = INVALID_NAME_CHARS.sub(" ", str(text or ""))
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text[:max_len].strip(" .") or "без названия"


def car_title(data: dict) -> str:
    """Название автомобиля: марка, модель, поколение."""
    parts = [str(data.get(key) or "").strip() for key in ("brand", "model", "generation")]
    return " ".join(part for part in parts if part).strip()


def favorites_storage_root() -> str:
    """Постоянное хранилище — только избранные объявления."""
    return favorites_root(PARSED_DIR_PERMANENT)


def temp_listings_root() -> str:
    """Временные папки разобранных объявлений (до добавления в избранное)."""
    return temp_root(TEMP_LISTINGS_DIR)


def storage_root(storage: str = None) -> str:
    """Устаревший режим из .env; для карточек используйте resolve_car_dir."""
    storage = storage or PHOTO_STORAGE
    if storage in _dir_cache:
        return _dir_cache[storage]
    if storage == "temp":
        path = tempfile.mkdtemp(prefix="avby_parsed_")
    elif storage == "cache":
        path = os.path.join(BASE_DIR, PARSED_DIR_CACHE)
    else:
        path = favorites_storage_root()
    os.makedirs(path, exist_ok=True)
    _dir_cache[storage] = path
    return path


def resolve_car_dir(uid: str) -> str | None:
    """Папка объявления по uid (временная или избранная)."""
    return resolve_listing_dir(
        os.path.join(BASE_DIR, LISTING_REGISTRY_FILE),
        uid,
        favorites_storage_root(),
        temp_listings_root(),
    )


def detect_source(url: str) -> str:
    if is_kufar_url(url) or KUFAR_URL_RE.search(url or ""):
        return "kufar"
    if AVBY_URL_RE.search(url or ""):
        return "avby"
    return ""


def ad_id(url: str, source: str = None) -> str:
    """ID объявления из ссылки."""
    source = source or detect_source(url) or "avby"
    if source == "kufar":
        kid = kufar_id_from_url(url)
        if kid:
            return kid
    last = url.rstrip("/").split("/")[-1]
    if last.isdigit():
        return last
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:8]


def listing_key(data: dict) -> str:
    source = data.get("source") or detect_source(data.get("url") or "") or "avby"
    return listing_uid(source, ad_id(data["url"], source))


def source_label(source: str) -> str:
    meta = SOURCE_META.get(source or "avby", SOURCE_META["avby"])
    return f"{meta['emoji']} {meta['title']}"


def display_path(path: str) -> str:
    """Путь для сообщения: относительный внутри проекта, абсолютный снаружи."""
    try:
        relative = os.path.relpath(path, BASE_DIR)
    except ValueError:
        return path
    return path if relative.startswith("..") else relative


def car_folder(root: str, data: dict) -> str:
    """Папка объявления: parsed_cars/<марка модель поколение>."""
    title = safe_name(car_title(data))
    advert = ad_id(data["url"])
    path = os.path.join(root, title)

    if os.path.isdir(path):
        marker = os.path.join(path, AD_ID_FILENAME)
        saved = None
        if os.path.exists(marker):
            try:
                with open(marker, "r", encoding="utf-8") as handle:
                    saved = handle.read().strip() or None
            except OSError:
                saved = None
        elif not os.listdir(path):
            saved = advert
        if saved != advert:
            path = os.path.join(root, safe_name(f"{title} ({advert})"))

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, AD_ID_FILENAME), "w", encoding="utf-8") as handle:
        handle.write(advert + "\n")
    return path


# ============================================================
#  СКАЧИВАНИЕ ФОТО
# ============================================================
def _download_one_photo(index: int, url: str, target_dir: str, prefix: str) -> str | None:
    path = None
    try:
        ext = os.path.splitext(urlparse(url).path)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            ext = ".jpg"
        filename = f"{prefix}_{index:02d}{ext}"
        path = os.path.join(target_dir, filename)

        if os.path.exists(path) and os.path.getsize(path) >= MIN_PHOTO_SIZE:
            return filename

        response = http_get(url, timeout=PHOTO_TIMEOUT, stream=True)
        if response.status_code != 200:
            warn(f"фото {index}: HTTP {response.status_code}")
            return None

        size = 0
        too_big = False
        with open(path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_PHOTO_SIZE:
                    too_big = True
                    break
                handle.write(chunk)

        if too_big:
            warn(f"фото {index}: больше {MAX_PHOTO_SIZE // (1024 * 1024)} МБ, пропускаю")
            os.remove(path)
            return None

        if size < MIN_PHOTO_SIZE:
            warn(f"фото {index}: всего {size // 1024} КБ, похоже на превью — удаляю")
            os.remove(path)
            return None

        return filename
    except Exception as exc:
        warn(f"фото {index}: ошибка {exc}")
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
        return None


def download_photos(photo_urls: list, target_dir: str, prefix: str = "photo", progress=None) -> list:
    """Параллельное скачивание фото в папку объявления."""
    if not photo_urls:
        return []

    total = len(photo_urls)
    slots: list = [None] * total
    workers = max(1, min(PHOTO_WORKERS, total))
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_download_one_photo, index, url, target_dir, prefix): index - 1
            for index, url in enumerate(photo_urls, 1)
        }
        for future in as_completed(futures):
            slot = futures[future]
            try:
                slots[slot] = future.result()
            except Exception as exc:
                warn(f"фото {slot + 1}: {exc}")
            done += 1
            if progress and (done == total or done % max(1, total // 4) == 0):
                progress(done, total)

    return [name for name in slots if name]


# ============================================================
#  ОТЧЁТ
# ============================================================
def _md_value(value, suffix: str = "") -> str:
    return f"{value}{suffix}" if value not in (None, "", 0) else "нет данных"


def build_report(data: dict, photo_files: list) -> str:
    """Markdown с характеристиками спарсенного объявления."""
    title = car_title(data)
    price_usd = data.get("price_usd")
    market_price = data.get("market_price_usd")
    source = data.get("source") or detect_source(data.get("url") or "")

    lines = [
        f"# {title}",
        "",
        f"- Источник: {SOURCE_META.get(source, SOURCE_META['avby'])['title']}",
        f"- advert_id: {ad_id(data['url'], source)}",
        f"- Ссылка: {data.get('url')}",
        f"- Разобрано: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Фото в папке: {len(photo_files)}",
        "",
        "## Цены",
        "",
        "| Параметр | Значение |",
        "| --- | --- |",
        f"| Цена в объявлении | {_md_value(price_usd, ' $')}"
        + (f" ({data['price_byn']:.0f} BYN)" if data.get("price_byn") else "") + " |",
        f"| Средняя цена по рынку | {_md_value(market_price, ' $')} |",
    ]
    if price_usd and market_price:
        diff = market_price - price_usd
        lines.append(f"| Разница с рынком | {diff:+d} $ ({diff / price_usd * 100:+.0f}%) |")

    lines += [
        "",
        "## Характеристики",
        "",
        "| Параметр | Значение |",
        "| --- | --- |",
        f"| Марка | {_md_value(data.get('brand'))} |",
        f"| Модель | {_md_value(data.get('model'))} |",
        f"| Поколение | {_md_value(data.get('generation'))} |",
        f"| Год | {_md_value(data.get('year'))} |",
        f"| Двигатель | {_md_value(data.get('engine_volume'), ' л')} |",
        f"| Тип двигателя | {_md_value(data.get('engine_type'))} |",
        f"| Мощность | {_md_value(data.get('power_hp'), ' л.с.')} |",
        f"| Коробка | {_md_value(data.get('gearbox'))} |",
        f"| Привод | {_md_value(data.get('drive'))} |",
        f"| Кузов | {_md_value(data.get('body'))} |",
        f"| Цвет | {_md_value(data.get('color'))} |",
        f"| Расход | {_md_value(data.get('fuel_consumption'), ' л/100 км')} |",
        f"| Пробег | {_md_value(data.get('mileage'), ' км')} |",
        "",
    ]

    report = data.get("damage_report") or {}
    if report.get("ok"):
        lines += ["## Анализ повреждений (фото)", ""]
        lines.append(
            f"- Проанализировано фото: {report.get('photos_analyzed', 0)}; "
            f"с дефектами: {report.get('photos_with_hits', 0)}"
        )
        for row in report.get("by_class") or []:
            lines.append(f"- {row.get('label', row.get('class'))}: {row.get('count')}")
        lines.append("")

    verdict = data.get("listing_verdict") or {}
    if verdict.get("ok"):
        lines += ["## Итоговый вердикт (LLM)", ""]
        raw = verdict.get("llm_raw") or {}
        if raw.get("verdict_ru"):
            lines.append(raw["verdict_ru"])
        lines.append("")

    description = (data.get("description") or "").strip()
    lines += ["## Описание продавца", ""]
    if description:
        lines += [f"> {line.strip()}" if line.strip() else ">" for line in description.split("\n")]
    else:
        lines.append("_На странице объявления не было текста описания._")

    lines += ["", "## Фото", ""]
    if photo_files:
        lines += [f"- {name}" for name in photo_files]
    else:
        lines.append("_Фото не скачаны._")

    lines.append("")
    return "\n".join(lines)


def write_report(car_dir: str, data: dict, photo_files: list) -> str:
    path = os.path.join(car_dir, REPORT_FILENAME)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(build_report(data, photo_files))
    return path


# ============================================================
#  СООБЩЕНИЕ С КАРТОЧКОЙ
# ============================================================
def esc(text) -> str:
    return html.escape(str(text if text is not None else ""), quote=False)


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}".replace(",", " ")
    except (TypeError, ValueError):
        return str(value)


def _expandable_block(title: str, body: str) -> str:
    body = (body or "").strip()
    if not body:
        return ""
    return f'<blockquote expandable><b>{esc(title)}</b>\n{body}</blockquote>'


def _build_specs_body(data: dict) -> str:
    specs = [
        ("Год", data.get("year"), "", False),
        ("Двигатель", data.get("engine_volume"), " л", False),
        ("Топливо", data.get("engine_type"), "", False),
        ("Мощность", data.get("power_hp"), " л.с.", False),
        ("Коробка", data.get("gearbox"), "", False),
        ("Привод", data.get("drive"), "", False),
        ("Кузов", data.get("body"), "", False),
        ("Цвет", data.get("color"), "", False),
        ("Расход", data.get("fuel_consumption"), " л/100 км", False),
        ("Пробег", data.get("mileage"), " км", True),
    ]
    lines = []
    for label, value, suffix, group_digits in specs:
        if value in (None, "", 0):
            continue
        shown = fmt_int(value) if group_digits else value
        lines.append(f"• {label}: <b>{esc(shown)}{suffix}</b>")
    return "\n".join(lines)


def build_listing_header(data: dict, *, favorite: bool = False) -> str:
    """Заголовок карточки: название, источник, цена."""
    title = car_title(data) or (data.get("title") or "объявление")
    price_usd = data.get("price_usd")
    market_price = data.get("market_price_usd")
    source = data.get("source") or detect_source(data.get("url") or "") or "avby"
    uid = listing_key(data)
    src = source_label(source)
    fav_mark = " ⭐" if favorite else ""

    lines = [
        f"🚗 <b>{esc(title)}</b>{fav_mark}",
        f"{src} · <code>{esc(uid)}</code>",
    ]
    if data.get("location"):
        lines.append(f"📍 {esc(data['location'])}")
    lines.append("")
    lines.append("💰 <b>Цена</b>")
    if price_usd:
        price_line = f"• Объявление: <b>{fmt_int(price_usd)} $</b>"
        if data.get("price_byn"):
            price_line += f" <i>({fmt_int(data['price_byn'])} BYN)</i>"
        lines.append(price_line)
    elif data.get("price_negotiable"):
        lines.append("• <i>Договорная</i>")
    else:
        lines.append("• <i>Не указана</i>")
    if market_price:
        diff = market_price - price_usd if price_usd else None
        lines.append(f"• Рынок av.by: <b>{fmt_int(market_price)} $</b>")
        if diff is not None:
            lines.append(f"• vs рынок: <b>{diff:+d} $</b>")
    return "\n".join(lines)


def build_listing_specs(data: dict) -> str:
    body = _build_specs_body(data)
    if not body:
        return "⚙️ <b>Характеристики</b>\n\n<i>Не указаны на сайте</i>"
    return "⚙️ <b>Характеристики</b>\n\n" + body


def build_listing_description_full(data: dict) -> str:
    text = (data.get("description") or "").strip()
    if not text:
        return "📝 <b>Описание</b>\n\n<i>Без текста в объявлении</i>"
    return "📝 <b>Описание</b>\n\n" + esc(text)


def build_listing_corrosion(data: dict) -> str:
    body = damage_block_html(data.get("damage_report"))
    return "\n".join(["🔍 <b>Коррозия по фото</b>", "", body])


def build_listing_catboost(data: dict) -> str:
    cb = data.get("catboost_insight") or {}
    if not cb.get("ok"):
        return ""
    return "💰 <b>Оценка CatBoost</b>\n\n" + insight_html(cb)


def build_listing_verdict_only(data: dict) -> str:
    verdict_html = verdict_block_html(data.get("listing_verdict") or {})
    if not verdict_html:
        return ""
    return "📋 <b>Вердикт</b>\n\n" + verdict_html


def build_listing_damage(data: dict) -> str:
    """Склейка для edit_message (устаревшие места без разбиения)."""
    parts = [build_listing_corrosion(data)]
    cb = build_listing_catboost(data)
    if cb:
        parts.append(cb)
    ver = build_listing_verdict_only(data)
    if ver:
        parts.append(ver)
    return "\n\n———\n\n".join(parts)


def scenario_scores_for_llm(data: dict) -> list[dict]:
    rows = []
    for case, score, _parts in use_case_scores(data):
        rows.append({
            "key": case["key"],
            "title": case["title"],
            "desc": case["desc"],
            "score": int(score),
            "verdict": _use_case_verdict(int(score)),
        })
    return rows


def format_damage_detail(report: dict) -> str:
    if not report:
        return "Анализ повреждений не выполнялся."
    if not report.get("ok"):
        return f"Анализ недоступен: {report.get('error', 'неизвестная ошибка')}"
    lines = [
        f"Проанализировано фото: {report.get('photos_analyzed', 0)}",
        f"С замечаниями: {report.get('photos_with_hits', 0)}",
        "",
    ]
    for hint in report.get("description_hints") or []:
        lines.append(f"• {hint}")
    if report.get("description_hints"):
        lines.append("")
    for row in report.get("by_class") or []:
        lines.append(f"• {row.get('label')}: {row.get('count')}")
    lines.append("")
    for item in report.get("per_photo") or []:
        hits = item.get("hits") or []
        heur = item.get("heuristic_score")
        if item.get("skipped") == "interior":
            lines.append(f"<i>{esc(item.get('file', ''))}</i> — салон, анализ пропущен")
            continue
        if not hits and heur is not None:
            lines.append(f"<i>{esc(item.get('file', ''))}</i> — оттенок ржавчины ~{heur * 100:.1f}%")
            continue
        if not hits:
            continue
        lines.append(f"<b>{esc(item.get('file', ''))}</b>")
        for hit in hits:
            lines.append(f"  — {hit.get('label')} ({hit.get('confidence')})")
    return "\n".join(lines)


def _send_photo_album(chat_id, prepared_paths: list) -> bool:
    paths = [p for p in prepared_paths if p and _file_nonempty(p)]
    if not paths:
        return False
    ok = False
    for group in chunk_list(paths, TG_PHOTO_GROUP):
        if len(group) == 1:
            ok = send_photo(chat_id, group[0]) or ok
            continue
        if send_media_group(chat_id, group, caption=None):
            ok = True
        else:
            for path in group:
                ok = send_photo(chat_id, path) or ok
            time.sleep(0.25)
    return ok


def send_listing_card(chat_id, data: dict, car_dir: str, saved: list, keyboard: dict = None) -> bool:
    """Карточка: заголовок → фото → характеристики → описание → коррозия → CatBoost → вердикт."""
    log = get_logger("card")
    uid = listing_key(data)
    in_fav = favorite_has(FAVORITES_FILE, chat_id, uid)
    keyboard = keyboard or _card_keyboard(data, chat_id)
    msgs_path = os.path.join(BASE_DIR, LISTING_MSGS_FILE)
    extra_ids: list[int] = []

    header = send_message(chat_id, build_listing_header(data, favorite=in_fav))
    header_id = header.get("message_id")
    if header_id:
        register_reply_target(msgs_path, chat_id, uid, header_id)

    paths = [os.path.join(car_dir, name) for name in saved]
    if paths:
        tmp_dir = tempfile.mkdtemp(prefix="tg_upload_")
        try:
            prepared = [
                p for p in (prepare_for_upload(path, tmp_dir) for path in paths) if p
            ]
            if prepared:
                log.info("отправка %s фото, uid=%s", len(prepared), uid)
                _send_photo_album(chat_id, prepared)
            else:
                mid = send_message(chat_id, "📷 <i>Фото скачаны, но не удалось подготовить к отправке</i>")
                if mid.get("message_id"):
                    register_reply_target(msgs_path, chat_id, uid, mid["message_id"])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        mid = send_message(chat_id, "📷 <i>Фото не скачаны</i>")
        if mid.get("message_id"):
            register_reply_target(msgs_path, chat_id, uid, mid["message_id"])

    spec = send_message(chat_id, build_listing_specs(data))
    if spec.get("message_id"):
        register_reply_target(msgs_path, chat_id, uid, spec["message_id"])
        extra_ids.append(spec["message_id"])

    send_long_message(chat_id, build_listing_description_full(data))

    corrosion = send_message(
        chat_id,
        build_listing_corrosion(data)
        + "\n\n<i>Ответьте реплаем на любое сообщение карточки — задам вопрос ИИ.</i>",
    )
    corrosion_id = corrosion.get("message_id")
    if corrosion_id:
        register_reply_target(msgs_path, chat_id, uid, corrosion_id)
        extra_ids.append(corrosion_id)

    cb_text = build_listing_catboost(data)
    corrosion_id = corrosion_id or 0
    if cb_text:
        cb_msg = send_message(chat_id, cb_text)
        if cb_msg.get("message_id"):
            register_reply_target(msgs_path, chat_id, uid, cb_msg["message_id"])
            extra_ids.append(cb_msg["message_id"])

    verdict_text = build_listing_verdict_only(data) or (
        "<i>Вердикт LLM недоступен</i>"
    )
    footer = send_message(chat_id, verdict_text, reply_markup=keyboard)
    footer_id = footer.get("message_id")
    if footer_id:
        register_reply_target(msgs_path, chat_id, uid, footer_id)

    if header_id and footer_id:
        save_listing_msg_ids(
            msgs_path, chat_id, uid, header_id, footer_id, extra_ids=extra_ids,
        )
    log.info("карточка отправлена uid=%s сообщений=%s", uid, 4 + len(extra_ids))
    return True


def update_listing_message(chat_id, message: dict, data: dict, keyboard: dict = None):
    """Обновляет заголовок (⭐) и блок вердикта с кнопками."""
    uid = listing_key(data)
    in_fav = favorite_has(FAVORITES_FILE, chat_id, uid)
    keyboard = keyboard or _card_keyboard(data, chat_id)
    msgs_path = os.path.join(BASE_DIR, LISTING_MSGS_FILE)
    ids = get_listing_msg_ids(msgs_path, chat_id, uid)

    if ids.get("header"):
        try:
            edit_message(chat_id, ids["header"], build_listing_header(data, favorite=in_fav))
        except TelegramError:
            pass

    footer_id = ids.get("footer") or ids.get("verdict") or message.get("message_id")
    verdict_text = build_listing_verdict_only(data) or build_listing_damage(data)
    try:
        edit_message(chat_id, footer_id, verdict_text, reply_markup=keyboard)
    except TelegramError:
        if message.get("photo"):
            edit_message_caption(chat_id, message["message_id"], verdict_text, reply_markup=keyboard)
        else:
            edit_message(chat_id, message["message_id"], verdict_text, reply_markup=keyboard)


def send_damage_visualization(chat_id, profile: dict, car_dir: str, saved: list) -> bool:
    paths = [os.path.join(car_dir, name) for name in saved if name]
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        send_message(chat_id, "Нет фото для подсветки.")
        return False
    report = profile.get("damage_report") or {}
    prefer: set[str] = set()
    for row in report.get("per_photo") or []:
        box_hits = [
            h
            for h in (row.get("hits") or [])
            if h.get("xyxy") and h.get("class") != "heuristic_rust"
        ]
        if box_hits:
            prefer.add(row.get("file") or "")
    prefer.discard("")
    if not prefer and not (report.get("detection_count") or report.get("photos_with_hits")):
        send_message(
            chat_id,
            "🖼 GLM не выделил ржавчину на фото кузова — подсветить нечего. "
            "Это согласуется с блоком «Повреждения» выше.",
        )
        return False
    vis_dir = os.path.join(car_dir, "damage_vis")
    annotated = render_annotated_photos(
        paths,
        vis_dir,
        model_file=damage_model_path(BASE_DIR, DAMAGE_MODEL),
        conf=DAMAGE_CONFIDENCE,
        min_conf=DAMAGE_MIN_CONF,
        imgsz=DAMAGE_IMGSZ,
        max_photos=DAMAGE_MAX_PHOTOS,
        hsv_threshold=DAMAGE_HSV_THRESHOLD,
        use_heuristic=DAMAGE_USE_HEURISTIC,
        skip_interior=DAMAGE_SKIP_INTERIOR,
        prefer_filenames=prefer or None,
        damage_report=report if report.get("ok") else None,
        glm_only=True,
    )
    if not annotated:
        send_message(
            chat_id,
            "Не удалось сохранить подсветку на диск (мало места или нет OpenCV/Pillow). "
            "Перезапустите бота и повторите.",
        )
        return False
    send_message(chat_id, f"🖼 <b>Подсветка коррозии</b> — {len(annotated)} фото")
    tmp_dir = tempfile.mkdtemp(prefix="tg_vis_")
    try:
        prepared = [
            p for p in (prepare_for_upload(path, tmp_dir) for path in annotated) if p
        ]
        return _send_photo_album(chat_id, prepared)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
#  РАЗБОР
# ============================================================
def parse_avby_listing(url: str) -> dict:
    """Полный разбор объявления av.by."""
    soup, err = fetch_soup(url)
    if err:
        return {"url": url, "error": err}

    brand, model, generation = parse_breadcrumb(soup)
    structured = parse_jsonld(soup)
    if not brand:
        brand = structured.get("brand")
    if not brand or not model:
        return {"url": url, "error": "не удалось определить марку и модель"}

    price_byn, price_usd = parse_price_usd(soup)
    if price_usd is None and structured.get("price_byn"):
        price_byn = structured["price_byn"]
        price_usd = int(price_byn / get_usd_rate())

    characteristics = parse_characteristics_block(soup)
    for key in ("year", "engine_volume", "engine_type", "gearbox", "body"):
        if not characteristics.get(key) and structured.get(key):
            characteristics[key] = structured[key]

    title_tag = soup.find("title")
    data = {
        "url": url,
        "error": None,
        "source": "avby",
        "title": title_tag.get_text(strip=True) if title_tag else None,
        "brand": brand,
        "model": model,
        "generation": generation,
        "price_byn": price_byn,
        "price_usd": price_usd,
        "market_price_usd": parse_market_price(soup),
        "description": parse_description(soup),
        "photos": collect_photos(soup),
    }
    data.update(characteristics)
    return data


def parse_kufar_listing(url: str) -> dict:
    """Разбор объявления Kufar из встроенного JSON страницы."""
    try:
        response = http_get(url)
    except Exception as exc:
        return {"url": url, "source": "kufar", "error": f"сеть недоступна: {exc}"}
    if response.status_code != 200:
        return {
            "url": url,
            "source": "kufar",
            "error": f"HTTP {response.status_code} — объявление снято или ссылка неверна",
        }
    data = parse_kufar_html(response.text, url)
    if data.get("error"):
        return data
    if data.get("price_usd") is None and data.get("price_byn") and not data.get("price_negotiable"):
        data["price_usd"] = int(data["price_byn"] / get_usd_rate())
    data.setdefault("source", "kufar")
    return data


def parse_listing(url: str) -> dict:
    """Разбор объявления с av.by или Kufar."""
    url = clean_url(url.strip())
    source = detect_source(url)
    if source == "kufar":
        return parse_kufar_listing(url)
    if source == "avby":
        return parse_avby_listing(url)
    if KUFAR_URL_RE.search(url):
        return parse_kufar_listing(url)
    if AVBY_URL_RE.search(url):
        return parse_avby_listing(url)
    return {
        "url": url,
        "error": "поддерживаются ссылки av.by и kufar.by (auto.kufar.by/vi/…)",
    }


# ============================================================
#  ОБЗОРЫ И СЦЕНАРИИ ИСПОЛЬЗОВАНИЯ
# ============================================================
def slugify(text: str) -> str:
    """Марка/модель в виде для адресов av.by: 'Grande Punto' -> 'grande-punto'."""
    text = str(text or "").lower().strip().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я\s-]", " ", text)
    text = re.sub(r"\s+|-+", " ", text).strip()
    return text.replace(" ", "-")


def brand_model_slug(data: dict) -> str:
    """Слаг марки и модели: «3 серия» -> «3», «RS e-tron GT» -> «rs-e-tron-gt»."""
    brand = slugify(data.get("brand"))
    model = slugify(data.get("model"))
    model = re.sub(r"-серия$", "", model)
    return f"{brand}-{model}".strip("-")


def generation_slug(data: dict) -> str:
    """Поколение в виде для страниц оценки: «I · Рестайлинг» -> «i-restajling». """
    generation = str(data.get("generation") or "").lower().replace("ё", "е")
    generation = re.sub(r"[^0-9a-zа-я\s·-]", " ", generation)
    generation = re.sub(r"\s*·\s*", "-", generation.strip())
    generation = re.sub(r"\s+", "-", generation)
    return generation.strip("-")


def _plus(text: str) -> str:
    """Текст запроса для URL: без HTML-мусора, пробелы -> +."""
    clean = re.sub(r"[<>\"'#&]", " ", str(text or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean.replace(" ", "+")


def _url_quote(text: str) -> str:
    """Подпись внутри href: html-атрибут не должен рвать разметку."""
    return str(text or "").replace("&", "&amp;").replace('"', "%22").replace("<", "%3C").replace(">", "%3E")


def review_links(data: dict) -> list:
    """Проверенные ссылки: каталог av.by, поиск по модели, сообщество владельцев."""
    slug = brand_model_slug(data)
    brand, _, model = slug.partition("-")
    model = model or brand
    short_title = " ".join(
        part for part in (str(data.get("brand") or "").strip(), str(data.get("model") or "").strip()) if part
    )
    title_query = _plus(short_title)
    price_query = _plus(f"{short_title} цена б/у")
    year = data.get("year")
    gen = generation_slug(data)
    community = f"https://av.by/community/cars/{brand}/{model}/{gen}" if gen else \
        f"https://av.by/community/cars/{brand}/{model}"

    links = [
        ("Каталог и цены на av.by", f"https://cars.av.by/{brand}/{model}"),
        ("Подборки по марке", f"https://cars.av.by/{brand}"),
        ("Обзоры в Google", f"https://www.google.com/search?q={title_query}+обзор"),
        ("Тест-драйвы на YouTube", f"https://www.youtube.com/results?search_query={title_query}+тест-драйв"),
        ("Типичные проблемы в Google", f"https://www.google.com/search?q={title_query}+типичные+проблемы"),
        ("Отзывы владельцев в Google", f"https://www.google.com/search?q={title_query}+отзывы+владельцев"),
        ("Бортовые журналы Drive2", f"https://www.drive2.ru/search?text={title_query}"),
        ("Материалы «За рулём»", f"https://www.zr.ru/search/?q={title_query}"),
        ("Сообщество владельцев на av.by", community),
        ("Перед покупкой: что проверить", "https://av.by/pages/kak_pravilno_pokupat_avto"),
        ("Оценка стоимости на av.by", "https://av.by/ocenka-avto"),
        ("Проверка автомобиля по VIN", "https://av.by/vin"),
        ("Сравните цены в Google", f"https://www.google.com/search?q={price_query}"),
    ]
    if year:
        links.insert(
            1,
            ("Объявления этого года", f"https://cars.av.by/{brand}/{model}?year[min]={year}&year[max]={year}"),
        )
    return links


def build_reviews(data: dict) -> str:
    """Обзоры автомобиля в интернете: ссылки на профильные ресурсы и видео."""
    lines = ["⭐️ <b>Обзоры в интернете</b>", f"<i>{esc(car_title(data))}</i>", ""]
    for index, (label, url) in enumerate(review_links(data)):
        if index == 1:
            lines.append("")
        lines.append(f'• <a href="{_url_quote(url)}">{esc(label)}</a>')
    lines += [
        "",
        "<i>Ссылки ведут на каталог модели на av.by, поиск по модели в Google/YouTube "
        "и профильные ресурсы. Модель в каталоге ищется по названию из объявления.</i>",
    ]
    return "\n".join(lines)


# ============================================================
#  СЦЕНАРИИ ИСПОЛЬЗОВАНИЯ: ОЦЕНКА 0–100 ПО ХАРАКТЕРИСТИКАМ
# ============================================================
CURRENT_YEAR = datetime.now().year

# Границы шкал: (значение, балл)
PRICE_POINTS = ((2000, 100), (4000, 90), (6000, 78), (9000, 65), (12000, 50), (18000, 35), (25000, 25), (40000, 15), (70000, 5))
AGE_POINTS = ((2, 100), (5, 92), (8, 80), (12, 65), (16, 50), (20, 35), (25, 25), (30, 15), (40, 5))
MILEAGE_POINTS = ((30000, 100), (80000, 90), (150000, 75), (200000, 62), (300000, 45), (400000, 30), (500000, 18))


def _curve(value, points) -> int:
    """Кусочно-линейная шкала: значение -> балл."""
    if value is None:
        return 50
    value = float(value)
    if value <= points[0][0]:
        return points[0][1]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if value <= x2:
            ratio = (value - x1) / (x2 - x1) if x2 != x1 else 0
            return int(round(y1 + (y2 - y1) * ratio))
    return points[-1][1]


def clamp(value: float, low: int = 0, high: int = 100) -> int:
    return int(max(low, min(high, round(value))))


def car_age(data: dict) -> int:
    return max(0, CURRENT_YEAR - int(data.get("year") or CURRENT_YEAR))


def is_electric(data: dict) -> bool:
    engine = (data.get("engine_type") or "").lower()
    return "электро" in engine or "гибрид" in engine


def score_affordability(data: dict) -> int:
    """Бюджет: цена покупки, возраст, пробег. Дорогая машина не может быть «дешёвой»."""
    price = data.get("price_usd")
    price_score = _curve(price, PRICE_POINTS)
    score = (
        0.45 * price_score
        + 0.35 * _curve(car_age(data), AGE_POINTS)
        + 0.20 * _curve(data.get("mileage"), MILEAGE_POINTS)
    )
    # потолок по цене: машину за 95 000 $ не назовёшь бюджетной
    if price and float(price) > 6000:
        score = min(score, price_score + 12)
    return clamp(score)


def score_maintenance(data: dict) -> int:
    """Дешевизна и простота обслуживания: механика, атмосферник, малый объём."""
    gearbox = (data.get("gearbox") or "").lower()
    engine = (data.get("engine_type") or "").lower()
    volume = float(data.get("engine_volume") or 0)
    power = float(data.get("power_hp") or 0)

    score = 62
    if "механика" in gearbox:
        score += 22
    elif "автомат" in gearbox:
        score += 6
    elif "робот" in gearbox or "вариатор" in gearbox:
        score -= 18

    if "бензин" in engine:
        score += 8
    elif "дизель" in engine:
        score -= 12
    elif is_electric(data):
        score -= 22  # высоковольтная батарея и сервис дороже

    if volume <= 1.6:
        score += 8
    elif volume > 3.0:
        score -= 15
    score -= max(0, (power - 200)) / 25  # мощные моторы обслуживать дороже
    # старые машины: запчасти в общем дешевле, но механикам дороже простой
    return clamp(score - car_age(data) * 0.6)


def score_fuel(data: dict) -> int:
    """Экономичность топлива: расход из объявления или оценка по мотору."""
    consumption = data.get("fuel_consumption")
    volume = float(data.get("engine_volume") or 0)
    power = float(data.get("power_hp") or 0)
    if is_electric(data):
        return 78 if "гибрид" in (data.get("engine_type") or "").lower() else 85

    if consumption:
        estimate = float(consumption)
    else:
        estimate = 4.0 + volume * 2.6
        if power > 200:
            estimate += 1.0
    # 4 л/100 км -> 100 баллов, 20 л -> ~5 баллов
    return clamp(105 - estimate * 5.5)


def score_condition(data: dict) -> int:
    """Надёжность как железа: возраст, пробег, признаки проблем в тексте."""
    gearbox = (data.get("gearbox") or "").lower()
    base = 0.55 * _curve(car_age(data), AGE_POINTS) + 0.45 * _curve(data.get("mileage"), MILEAGE_POINTS)
    if "робот" in gearbox or "вариатор" in gearbox:
        base -= 10
    description = (data.get("description") or "").lower()
    bad_words = ("гнил", "ржав", "корроз", "рыжик", "варить", "сварк", "стук", "дымит",
                 "троит", "пинает", "рывк", "не заводится", "масложор")
    found = sum(1 for word in bad_words if word in description)
    base -= found * 12
    if any(word in description for word in ("капремонт", "перебрали", "новый мотор", "обслужен")):
        base += 6
    return clamp(base)


def score_space(data: dict) -> int:
    """Простор: кузов, число дверей (из описания), возраст как показатель размера."""
    body = (data.get("body") or "").lower()
    score = {"универсал": 88, "минивэн": 92, "внедорожник": 88, "кроссовер": 82,
             "седан": 72, "лифтбек": 72, "фургон": 85, "микроавтобус": 95,
             "хэтчбек": 60, "купе": 42, "кабриолет": 35, "родстер": 30}.get(body, 65)
    if "5 дв" in (data.get("description") or ""):
        score += 5
    if data.get("power_hp") and float(data["power_hp"]) > 300:
        score -= 8  # большие моторы = меньше места под капотом и салон
    return clamp(score)


def score_offroad(data: dict) -> int:
    """Загород и плохие дороги: привод, кузов, тяга."""
    drive = (data.get("drive") or "").lower()
    body = (data.get("body") or "").lower()
    volume = float(data.get("engine_volume") or 0)
    score = 50
    if "полный привод" in drive:
        score += 22
    elif "задний привод" in drive:
        score += 6
    if body in ("внедорожник", "кроссовер", "универсал"):
        score += 16
    elif body in ("седан", "хэтчбек", "купе", "кабриолет"):
        score -= 8
    if volume >= 2.0:
        score += 8
    elif 0 < volume < 1.2:
        score -= 10
    if "дизель" in (data.get("engine_type") or "").lower():
        score += 6
    return clamp(score)


def score_dynamics(data: dict) -> int:
    """Динамика и удовольствие от вождения."""
    power = float(data.get("power_hp") or 0)
    volume = float(data.get("engine_volume") or 0)
    drive = (data.get("drive") or "").lower()
    gearbox = (data.get("gearbox") or "").lower()
    if is_electric(data):
        base = 70
    else:
        ratio = power / volume if volume else 0
        base = 30
        if ratio >= 150:
            base = 95
        elif ratio >= 110:
            base = 85
        elif ratio >= 90:
            base = 72
        elif ratio >= 70:
            base = 58
        elif ratio >= 50:
            base = 45
    if "задний привод" in drive:
        base += 6
    if "механика" in gearbox:
        base += 4
    return clamp(base)


def score_city(data: dict) -> int:
    """Удобство в городе: габариты, расход, коробка, маневренность."""
    body = (data.get("body") or "").lower()
    size = {"хэтчбек": 90, "лифтбек": 85, "седан": 75, "купе": 60, "кроссовер": 70,
            "универсал": 66, "внедорожник": 55, "минивэн": 50, "микроавтобус": 42,
            "фургон": 45}.get(body, 70)
    gearbox = (data.get("gearbox") or "").lower()
    box = 18 if "автомат" in gearbox else 8
    return clamp(0.5 * size + 0.35 * score_fuel(data) + box)


def score_first_car(data: dict) -> int:
    """Первая машина: недорогая, простая, прощает ошибки, дешёвый ремонт."""
    price = float(data.get("price_usd") or 0)
    power = float(data.get("power_hp") or 0)
    base = 0.4 * score_affordability(data) + 0.35 * score_maintenance(data) + 0.25 * score_condition(data)
    if power > 250:
        base -= 20  # слишком мощная для новичка
    if price > 15000:
        base = min(base, 35)  # первая машина обычно не за такие деньги
    body = (data.get("body") or "").lower()
    if body in ("хэтчбек", "седан", "лифтбек"):
        base += 4
    return clamp(base)


USE_CASES = (
    {"key": "student", "title": "🎓 Студент", "desc": "минимальный бюджет и простая механика",
     "weights": (("Цена и возраст", 40, score_affordability),
                 ("Простота обслуживания", 25, score_maintenance),
                 ("Экономичность", 20, score_fuel),
                 ("Надёжность", 15, score_condition))},
    {"key": "traveler", "title": "🛣 Много ездить", "desc": "пробеги, надёжность, экономичность",
     "weights": (("Надёжность", 40, score_condition),
                 ("Экономичность", 30, score_fuel),
                 ("Простор", 20, score_space),
                 ("Цена и возраст", 10, score_affordability))},
    {"key": "saver", "title": "💰 Экономить", "desc": "низкий расход и недорогое обслуживание",
     "weights": (("Экономичность", 40, score_fuel),
                 ("Простота обслуживания", 35, score_maintenance),
                 ("Цена и возраст", 25, score_affordability))},
    {"key": "first_car", "title": "🔰 Первая машина", "desc": "прощает ошибки новичка, дёшев ремонт",
     "weights": (("Первая машина", 45, score_first_car),
                 ("Надёжность", 30, score_condition),
                 ("Экономичность", 25, score_fuel))},
    {"key": "daily", "title": "🏙 Каждый день", "desc": "город: габариты, расход, коробка",
     "weights": (("Удобство в городе", 55, score_city),
                 ("Надёжность", 25, score_condition),
                 ("Экономичность", 20, score_fuel))},
    {"key": "family", "title": "👨‍👩‍👧 Семья", "desc": "места, багажник, безопасность",
     "weights": (("Простор", 50, score_space),
                 ("Надёжность", 30, score_condition),
                 ("Удобство в городе", 20, score_city))},
    {"key": "country", "title": "🏞 Загород", "desc": "проходимость, тяга, кузов",
     "weights": (("Проходимость", 50, score_offroad),
                 ("Надёжность", 30, score_condition),
                 ("Простор", 20, score_space))},
    {"key": "enthusiast", "title": "🔧 Энтузиаст", "desc": "динамика, привод, простор для тюнинга",
     "weights": (("Динамика", 60, score_dynamics),
                 ("Надёжность", 30, score_condition),
                 ("Цена и возраст", 10, score_affordability))},
)


def use_case_scores(data: dict) -> list:
    """Список (сценарий, итоговый балл, слагаемые) по всем сценариям."""
    results = []
    for case in USE_CASES:
        total = 0.0
        parts = []
        for label, weight, scorer in case["weights"]:
            value = scorer(data)
            total += value * weight / 100.0
            parts.append((label, weight, value))
        results.append((case, clamp(total), parts))
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def _use_case_verdict(score: int) -> str:
    if score >= 85:
        return "отлично подходит ✅"
    if score >= 70:
        return "подходит 🟢"
    if score >= 55:
        return "подходит с оговорками 🟡"
    if score >= 40:
        return "скорее не подходит 🟠"
    return "не подходит ❌"


def build_use_cases(data: dict) -> str:
    """Насколько машина подходит под разные сценарии использования."""
    results = use_case_scores(data)
    lines = ["🎯 <b>Насколько подходит</b>", f"<i>{esc(car_title(data))}</i>", ""]

    # ключевые признаки машины: без них баллы сложно проверить глазами
    traits = [
        ("Возраст", f"{car_age(data)} лет"),
        ("Пробег", f"{fmt_int(data['mileage'])} км" if data.get("mileage") else "не указан"),
        ("Цена", f"{fmt_int(data['price_usd'])} $" if data.get("price_usd") else "не найдена"),
    ]
    lines.append("<i>" + " · ".join(f"{label}: {value}" for label, value in traits) + "</i>")
    lines.append("")

    for case, score, parts in results:
        lines.append(f"{case['title']} — <b>{score}/100</b> · {_use_case_verdict(score)}")
        weakest = min(parts, key=lambda part: part[2])
        lines.append(f"<i>{case['desc']} · слабее всего: {weakest[0].lower()} ({weakest[2]}/100)</i>")

    best_case, best_score, _ = results[0]
    worst_case, worst_score, _ = results[-1]
    top_label = best_case["title"].split(" ", 1)[-1]
    low_label = worst_case["title"].split(" ", 1)[-1]
    lines += [
        "",
        _price_note(data),
        "",
        "<i>Баллы считаются по цене, возрасту, пробегу, коробке, мотору, кузову, "
        "приводу и тексту объявления. Шкала условная, это ориентир для сравнения "
        "объявлений между собой.</i>",
    ]
    return "\n".join(lines)


def _price_note(data: dict) -> str:
    """Сравнение цены объявления со средним рынком av.by."""
    price = data.get("price_usd")
    market = data.get("market_price_usd")
    if not price or not market:
        return "<i>Средняя цена по рынку не определена — оценивайте объявления между собой.</i>"
    diff = market - price
    percent = abs(diff) / market * 100
    if diff >= 0:
        return (f"💵 Цена ниже рынка av.by на <b>{fmt_int(diff)} $</b> — "
                f"{percent:.0f}% от средней <b>{fmt_int(market)} $</b>")
    return (f"💵 Цена выше рынка av.by на <b>{fmt_int(abs(diff))} $</b> — "
            f"{percent:.0f}% от средней <b>{fmt_int(market)} $</b>")


WELCOME_TEXT = (
    "👋 <b>Привет! Я разбираю объявления об авто с av.by и Kufar.</b>\n\n"
    "Пришлите ссылку — пришлю карточку по шагам:\n"
    "название → фото → характеристики → <b>полное описание</b> → анализ повреждений.\n\n"
    "Примеры:\n"
    "<code>https://cars.av.by/ford/fusion/138094788</code>\n"
    "<code>https://auto.kufar.by/vi/1098086347</code>\n\n"
    "Внизу чата — кнопки меню. Избранное и подсветка коррозии — под карточкой."
)

HELP_TEXT = (
    "ℹ️ <b>Как это работает</b>\n\n"
    "1. Откройте объявление на av.by или auto.kufar.by.\n"
    "2. Скопируйте ссылку.\n"
    "3. Отправьте её боту (можно несколько за раз).\n\n"
    "<b>Что придёт в чат</b>\n"
    "• заголовок с ценой;\n"
    "• альбом фото;\n"
    "• характеристики;\n"
    "• описание объявления целиком (несколько сообщений, если текст длинный);\n"
    "• коррозия по фото, CatBoost, вердикт ИИ — <b>отдельными сообщениями</b>;\n"
    "• кнопки: избранное, подробный отчёт, подсветка коррозии.\n\n"
    "<b>Вопросы по карточке</b>\n"
    "Ответьте (reply) на любое сообщение разбора — задайте вопрос, например: "
    "«почему высокий риск ремонта мотора?» — ответит ИИ по данным объявления.\n\n"
    "<b>Логи в консоли</b>: <code>--verbose</code> или <code>BOT_LOG_LEVEL=DEBUG</code> в .env.\n\n"
    "<b>Хранение на диске</b>\n"
    "• разбор — во временной папке (.cache/temp_listings);\n"
    "• навсегда — только объявления в <b>избранном</b> (parsed_cars).\n\n"
    "<b>Кнопки под карточкой</b>\n"
    "☆ Избранное · 🔍 повреждения · 🖼 подсветка коррозии · ссылка на сайт\n\n"
    "<b>Команды</b>\n"
    "/start — приветствие\n"
    "/help — эта подсказка\n"
    "/favorites — сохранённые объявления"
)


def handle_url(chat_id, url: str, storage: str = None) -> bool:
    """Разбор одной ссылки: прогресс, карточка, описание, фото."""
    url = clean_url(url.strip())
    src_hint = source_label(detect_source(url)) if detect_source(url) else "🌐"
    progress = send_message(
        chat_id,
        f"🔎 <b>Разбираю объявление…</b>\n{src_hint}\n<code>{esc(url)}</code>",
    )
    progress_id = progress.get("message_id")

    data = parse_listing(url)
    if data.get("error"):
        text = (
            "❌ <b>Не удалось разобрать объявление</b>\n\n"
            f"<code>{esc(url)}</code>\n\n"
            f"Причина: <i>{esc(data['error'])}</i>\n\n"
            "Проверьте, что ссылка открывается в браузере и объявление ещё активно."
        )
        if progress_id:
            edit_message(chat_id, progress_id, text)
        else:
            send_message(chat_id, text)
        return False

    uid = listing_key(data)
    car_dir = prepare_temp_listing_dir(
        temp_listings_root(),
        uid,
        ad_id(data["url"], data.get("source")),
    )
    register_listing(
        os.path.join(BASE_DIR, LISTING_REGISTRY_FILE),
        uid,
        car_dir,
        "temp",
    )
    photo_urls = data.get("photos") or []

    if photo_urls and progress_id:
        edit_message(
            chat_id, progress_id,
            f"🚗 <b>{esc(car_title(data))}</b>\n\n"
            f"⏳ Скачиваю фото: 0 из {len(photo_urls)}",
        )

    def progress(index, total):
        if progress_id and index == total:
            edit_message(
                chat_id, progress_id,
                f"🚗 <b>{esc(car_title(data))}</b>\n\n"
                f"⏳ Скачиваю фото: {index} из {total} — отправляю в чат…",
            )

    saved = download_photos(photo_urls, car_dir, progress=progress)
    data["photos_saved"] = saved
    parse_log = get_logger("parse")
    parse_log.info("%s скачано фото=%s url=%s", uid, len(saved), url[:80])

    if DAMAGE_ENABLED and saved:
        if progress_id:
            edit_message(
                chat_id,
                progress_id,
                f"🚗 <b>{esc(car_title(data))}</b>\n\n"
                f"🔍 Анализирую кузов по {min(len(saved), DAMAGE_MAX_PHOTOS)} фото…",
            )
        photo_paths = [os.path.join(car_dir, name) for name in saved]
        data["damage_report"] = analyze_car_photos(
            photo_paths,
            description=data.get("description") or "",
            max_photos=DAMAGE_MAX_PHOTOS,
            skip_interior=DAMAGE_SKIP_INTERIOR,
            backend=DAMAGE_BACKEND,
            llm_box_timeout=DAMAGE_GLM_TIMEOUT,
            model_file=damage_model_path(BASE_DIR, DAMAGE_MODEL)
            if DAMAGE_BACKEND == "yolo"
            else "",
        )
        dr = data["damage_report"] or {}
        if dr.get("ok"):
            parse_log.info(
                "damage uid=%s photos=%s body=%s hits=%s detections=%s",
                uid,
                dr.get("photos_analyzed"),
                dr.get("photos_body_analyzed"),
                dr.get("photos_with_hits"),
                dr.get("detection_count"),
            )
        else:
            parse_log.warning("damage failed uid=%s err=%s", uid, dr.get("error"))
        data["scenario_scores"] = scenario_scores_for_llm(data)
        try:
            data["catboost_insight"] = predict_price_insight(data)
        except Exception as exc:
            data["catboost_insight"] = {"ok": False, "error": str(exc)}
        if LISTING_VERDICT_ENABLED:
            if progress_id:
                edit_message(
                    chat_id,
                    progress_id,
                    f"🚗 <b>{esc(car_title(data))}</b>\n\n"
                    "🧠 Итоговый вердикт (GLM + фото + сценарии)…",
                )
            data["listing_verdict"] = generate_listing_verdict(
                data,
                scenario_rows=data["scenario_scores"],
            )
        else:
            data["listing_verdict"] = {"ok": False, "error": "отключено"}
    else:
        data["damage_report"] = {"ok": False, "error": "отключено"}
        data["listing_verdict"] = {"ok": False, "error": "нет фото"}

    write_report(car_dir, data, saved)
    data["storage_tier"] = "temp"
    folder = display_path(car_dir)
    data["storage_folder"] = folder
    write_profile(car_dir, data)

    try:
        keyboard = _card_keyboard(data, chat_id)
        if progress_id:
            delete_message(chat_id, progress_id)
            progress_id = None
        send_listing_card(chat_id, data, car_dir, saved, keyboard)
    except (TelegramError, requests.RequestException) as exc:
        error(f"Telegram после разбора {url}: {exc}")
        try:
            send_with_menu(
                chat_id,
                "⚠️ <b>Объявление разобрано</b>, но Telegram долго не отвечал при отправке.\n\n"
                f"📁 Папка: <code>{esc(folder)}</code>\n"
                f"📷 Фото на диске: {len(saved)}\n\n"
                f"<i>{esc(exc)}</i>\n\n"
                "Повторите ссылку через минуту или проверьте VPN/интернет.",
            )
        except (TelegramError, requests.RequestException):
            pass
        return True

    return True


def handle_message(message: dict, storage: str = None, verbose: bool = False):
    chat_id = message["chat"]["id"]
    text = (message.get("text") or "").strip()
    log_api = get_logger("telegram")
    if verbose or text:
        log_api.debug("chat=%s text=%r", chat_id, text[:200])

    if not text:
        send_with_menu(chat_id, "Пришлите ссылку на объявление (av.by или Kufar).")
        return

    reply_to = message.get("reply_to_message")
    if reply_to and reply_to.get("message_id"):
        urls_in = URL_PATTERN.findall(text)
        if not urls_in and not text.startswith("/"):
            msgs_path = os.path.join(BASE_DIR, LISTING_MSGS_FILE)
            uid = uid_for_message(msgs_path, chat_id, reply_to["message_id"])
            if uid:
                profile = load_profile(uid, storage)
                if profile:
                    quoted = (reply_to.get("text") or reply_to.get("caption") or "")[:2000]
                    wait = send_message(
                        chat_id,
                        "💭 <i>Уточняю по карточке…</i>",
                        reply_to=message["message_id"],
                    )
                    log_api.info("QA uid=%s question=%r", uid, text[:120])
                    result = answer_listing_question(profile, text, quoted_text=quoted)
                    ans = result.get("text") if result.get("ok") else result.get("error", "ошибка")
                    body = f"💬 <b>Ответ</b>\n\n{esc(ans)}"
                    if result.get("model"):
                        body += f"\n\n<i>{esc(result['model'])}</i>"
                    if wait.get("message_id"):
                        try:
                            edit_message(chat_id, wait["message_id"], body)
                        except TelegramError:
                            send_message(chat_id, body, reply_to=message["message_id"])
                    else:
                        send_message(chat_id, body, reply_to=message["message_id"])
                    return
                send_message(
                    chat_id,
                    "Карточка устарела — разберите ссылку заново.",
                    reply_to=message["message_id"],
                )
                return

    action = menu_action(text)
    if action == "start" or text.startswith("/start"):
        send_with_menu(chat_id, WELCOME_TEXT)
        return
    if action == "help" or text.startswith("/help"):
        send_with_menu(chat_id, HELP_TEXT)
        return
    if action == "favorites" or text.startswith("/favorites"):
        send_favorites_list(chat_id)
        return
    if action == "examples":
        send_with_menu(chat_id, LINK_EXAMPLES_TEXT)
        return

    urls = URL_PATTERN.findall(text)
    if not urls:
        send_with_menu(
            chat_id,
            "🤔 В сообщении нет ссылки.\n\n"
            "Нажмите «📎 Пример ссылки» или вставьте URL объявления.",
        )
        return

    unique = list(dict.fromkeys(urls))
    if len(unique) > 1:
        send_message(chat_id, f"📥 Принял ссылок: <b>{len(unique)}</b>. Начинаю по порядку.")

    for url in unique:
        try:
            handle_url(chat_id, url, storage)
        except TelegramError as exc:
            error(f"Telegram API: {exc}")
            try:
                send_with_menu(chat_id, f"⚠️ Ошибка Telegram API: <i>{esc(exc)}</i>")
            except (TelegramError, requests.RequestException):
                pass
        except requests.RequestException as exc:
            error(f"Telegram сеть при разборе {url}: {exc}")
            try:
                send_with_menu(
                    chat_id,
                    f"⚠️ Сеть до Telegram: <i>{esc(exc)}</i>\n\n"
                    "Проверьте интернет и отправьте ссылку ещё раз.",
                )
            except (TelegramError, requests.RequestException):
                pass
        except Exception as exc:
            error(f"сбой при разборе {url}: {exc}")
            try:
                send_with_menu(
                    chat_id,
                    f"⚠️ Сбой при разборе <code>{esc(url)}</code>:\n<i>{esc(exc)}</i>",
                )
            except (TelegramError, requests.RequestException):
                pass


def write_profile(car_dir: str, data: dict):
    """Кладёт в папку автомобиля поля, нужные для кнопок под карточкой."""
    fields = (
        "url", "source", "brand", "model", "generation", "year", "engine_volume", "engine_type",
        "power_hp", "gearbox", "drive", "body", "color", "fuel_consumption", "mileage",
        "price_byn", "price_usd", "market_price_usd", "price_negotiable",
        "description", "location", "title", "storage_tier", "damage_report",
        "scenario_scores", "catboost_insight", "listing_verdict",
        "photos_saved", "storage_folder",
    )
    profile = {key: data.get(key) for key in fields}
    profile["uid"] = data.get("uid") or listing_key(data)
    path = os.path.join(car_dir, PROFILE_FILENAME)
    os.makedirs(car_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(profile, handle, ensure_ascii=False, indent=2)


def load_profile(uid_or_advert: str, storage: str = None) -> dict:
    """Профиль объявления по uid (source:id) или числовому id с av.by."""
    target_uid = uid_or_advert if ":" in uid_or_advert else None
    if target_uid:
        folder = resolve_car_dir(target_uid)
        if folder:
            path = os.path.join(folder, PROFILE_FILENAME)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    return json.load(handle)
            except (OSError, ValueError):
                pass
    for root in (favorites_storage_root(), temp_listings_root()):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name, PROFILE_FILENAME)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    profile = json.load(handle)
            except (OSError, ValueError):
                continue
            profile_uid = profile.get("uid")
            if not profile_uid:
                src = profile.get("source") or "avby"
                profile_uid = listing_uid(src, ad_id(profile.get("url") or "", src))
            if target_uid and profile_uid == target_uid:
                return profile
            if not target_uid and ad_id(profile.get("url") or "") == uid_or_advert:
                return profile
    return {}


def _favorite_entry(profile: dict) -> dict:
    return {
        "uid": profile.get("uid") or listing_key(profile),
        "url": profile.get("url"),
        "source": profile.get("source") or "avby",
        "title": car_title(profile) or profile.get("title") or "",
        "price_usd": profile.get("price_usd"),
        "folder": profile.get("storage_folder"),
    }


def send_favorites_list(chat_id):
    items = favorites_for_chat(FAVORITES_FILE, chat_id)
    if not items:
        send_with_menu(
            chat_id,
            "⭐ <b>Избранное пусто.</b>\n\nРазберите объявление и нажмите «В избранное» под карточкой.",
        )
        return
    lines = ["⭐ <b>Избранное</b>", f"<i>{len(items)} объявлений</i>", ""]
    keyboard_rows = []
    for index, item in enumerate(items[:15], 1):
        title = item.get("title") or item.get("url") or "без названия"
        src = source_label(item.get("source") or "avby")
        price = item.get("price_usd")
        price_s = f" · {fmt_int(price)} $" if price else ""
        lines.append(f"{index}. {src} <b>{esc(title)}</b>{price_s}")
        uid = item.get("uid")
        if uid:
            keyboard_rows.append([
                {"text": f"📂 {index}", "callback_data": f"bk:{uid}"},
                {"text": "🗑", "callback_data": f"fr:{uid}"},
            ])
    send_long_message(
        chat_id,
        "\n".join(lines),
        reply_markup={"inline_keyboard": keyboard_rows} if keyboard_rows else main_reply_keyboard(),
    )


def _listing_photo_names(car_dir: str | None) -> list:
    if not car_dir or not os.path.isdir(car_dir):
        return []
    return sorted(
        name for name in os.listdir(car_dir)
        if name.lower().startswith("photo_") and not name.endswith(".md")
    )


def _resolve_listing_folder(profile: dict, uid: str) -> str | None:
    folder = resolve_car_dir(uid)
    if folder and os.path.isdir(folder):
        return folder
    rel = profile.get("storage_folder")
    if rel:
        folder = rel if os.path.isabs(rel) else os.path.join(BASE_DIR, rel)
        if os.path.isdir(folder):
            return folder
    return None


def _card_keyboard(data: dict, chat_id=None) -> dict:
    uid = listing_key(data)
    in_fav = favorite_has(FAVORITES_FILE, chat_id, uid) if chat_id is not None else False
    fav_btn = (
        {"text": "★ Убрать из избранного", "callback_data": f"fr:{uid}"}
        if in_fav
        else {"text": "☆ В избранное", "callback_data": f"fa:{uid}"}
    )
    open_label = SOURCE_META.get(data.get("source") or "avby", SOURCE_META["avby"])["open"]
    rows = [[fav_btn]]
    if (data.get("damage_report") or {}).get("ok"):
        row = [{"text": "🔍 Повреждения", "callback_data": f"dmg:{uid}"}]
        if DAMAGE_ENABLED:
            row.append({"text": "🖼 Подсветка коррозии", "callback_data": f"vis:{uid}"})
        rows.append(row)
    rows.append([{"text": f"🔗 {open_label}", "url": data["url"]}])
    return {"inline_keyboard": rows}


def handle_callback(callback: dict, storage: str = None):
    callback_id = callback.get("id")
    raw = callback.get("data") or ""
    chat_id = callback["message"]["chat"]["id"]

    if ":" not in raw:
        if callback_id:
            tg_call("answerCallbackQuery", {"callback_query_id": callback_id})
        return

    action, uid = raw.split(":", 1)
    if callback_id:
        try:
            tg_call("answerCallbackQuery", {"callback_query_id": callback_id})
        except TelegramError:
            pass
        callback_id = None
    registry = os.path.join(BASE_DIR, LISTING_REGISTRY_FILE)

    if action in ("fa", "fr"):
        if action == "fa":
            profile = load_profile(uid, storage)
            if not profile:
                if callback_id:
                    tg_call("answerCallbackQuery", {
                        "callback_query_id": callback_id,
                        "text": "Сначала разберите объявление по ссылке",
                        "show_alert": True,
                    })
                return
            src = _resolve_listing_folder(profile, uid)
            dest = car_folder(favorites_storage_root(), profile)
            if src and os.path.isdir(src):
                move_listing_to_favorites(registry, uid, src, dest)
                profile["storage_folder"] = display_path(dest)
                profile["storage_tier"] = "favorite"
                write_profile(dest, profile)
            favorite_add(FAVORITES_FILE, chat_id, _favorite_entry(profile))
            if callback_id:
                tg_call("answerCallbackQuery", {
                    "callback_query_id": callback_id,
                    "text": "В избранном — сохранено в parsed_cars",
                })
        else:
            favorite_remove(FAVORITES_FILE, chat_id, uid)
            entry = get_registry_entry(registry, uid)
            if entry and entry.get("tier") == "favorite":
                delete_listing_folder(entry.get("path"))
                remove_registry_entry(registry, uid)
            if callback_id:
                tg_call("answerCallbackQuery", {"callback_query_id": callback_id, "text": "Убрано из избранного"})
        profile = load_profile(uid, storage)
        if profile:
            update_listing_message(
                chat_id, callback["message"], profile, _card_keyboard(profile, chat_id),
            )
        return

    if action == "dmg":
        profile = load_profile(uid, storage)
        if callback_id:
            tg_call("answerCallbackQuery", {"callback_query_id": callback_id})
        if profile:
            send_long_message(
                chat_id,
                "🔍 <b>Повреждения на фото</b>\n\n" + format_damage_detail(profile.get("damage_report")),
            )
        return

    if action == "vis":
        if callback_id:
            try:
                tg_call("answerCallbackQuery", {
                    "callback_query_id": callback_id,
                    "text": "Строю подсветку…",
                })
            except TelegramError:
                pass
        profile = load_profile(uid, storage)
        if not profile:
            send_message(chat_id, "Объявление не найдено — разберите ссылку заново.")
            return
        if not DAMAGE_ENABLED:
            send_message(chat_id, "Анализ повреждений отключён в настройках.")
            return
        folder = _resolve_listing_folder(profile, uid)
        saved = profile.get("photos_saved") or _listing_photo_names(folder)
        if isinstance(saved, list) and saved and isinstance(saved[0], str) and os.path.sep in saved[0]:
            saved = [os.path.basename(p) for p in saved]
        send_damage_visualization(chat_id, profile, folder or "", saved)
        return

    profile = load_profile(uid, storage)
    if not profile:
        if callback_id:
            tg_call("answerCallbackQuery", {
                "callback_query_id": callback_id,
                "text": "Объявление не найдено. Разберите ссылку снова.",
                "show_alert": True,
            })
        return

    if action == "bk":
        if callback_id:
            tg_call("answerCallbackQuery", {"callback_query_id": callback_id})
        folder = _resolve_listing_folder(profile, uid)
        saved = profile.get("photos_saved") or _listing_photo_names(folder)
        if isinstance(saved, list) and saved and not isinstance(saved[0], str):
            saved = _listing_photo_names(folder)
        elif isinstance(saved, list) and saved and os.path.sep in str(saved[0]):
            saved = [os.path.basename(p) for p in saved]
        send_listing_card(chat_id, profile, folder or "", saved, _card_keyboard(profile, chat_id))
        return

    if callback_id:
        tg_call("answerCallbackQuery", {"callback_query_id": callback_id})


def acquire_instance_lock(port: int = None) -> bool:
    """Занимает локальный порт: второй экземпляр бота не запустится.

    Порт освобождается сам при завершении процесса, поэтому «висячих» блокировок нет.
    Порт 0 отключает проверку (если нужно запускать несколько ботов с разными токенами).
    """
    global _instance_socket
    port = TG_LOCK_PORT if port is None else port
    if port <= 0:
        return True
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # SO_REUSEADDR на Windows разрешает повторную привязку — не используем
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
    except OSError:
        sock.close()
        return False
    _instance_socket = sock
    return True


def release_instance_lock():
    global _instance_socket
    if _instance_socket is not None:
        try:
            _instance_socket.close()
        except OSError:
            pass
        _instance_socket = None


def run_bot(storage: str = None, verbose: bool = False, once: bool = False) -> int:
    token = bot_token()
    if not token:
        error("не задан токен бота: добавьте TG_bot_api=... в .env")
        return 1
    if not TOKEN_PATTERN.match(token):
        error("токен бота не похож на токен Telegram (ожидается вида 123456:AA...)")
        return 1

    # два экземпляра одновременно получать сообщения не могут:
    # Telegram отдаёт Conflict, а ответы в чат дублируются
    if not acquire_instance_lock():
        error("уже запущен другой экземпляр бота (порт " + str(TG_LOCK_PORT) + " занят)")
        error("остановите его и запустите снова; при необходимости смените TG_LOCK_PORT в .env")
        return 1

    try:
        me = tg_call("getMe")
    except TelegramError as exc:
        error(f"Telegram не принял токен: {exc}")
        return 1

    setup_logging(verbose=verbose)
    boot = get_logger("bot")
    log(f"Бот @{me.get('username')} запущен. Настройки: {settings_source()}")
    boot.info(
        "damage=%s car_detect=%s backend=%s log_level=%s",
        DAMAGE_ENABLED,
        __import__("car_roi").car_detect_enabled(),
        DAMAGE_BACKEND,
        __import__("logging").getLogger("kursach").level,
    )
    removed = cleanup_stale_temp(
        temp_listings_root(),
        os.path.join(BASE_DIR, LISTING_REGISTRY_FILE),
        TEMP_LISTING_TTL_HOURS,
    )
    if removed:
        log(f"Очищено временных папок: {removed}")
    log(f"Избранное на диске: {display_path(favorites_storage_root())}")
    log(f"Временный разбор: {display_path(temp_listings_root())}")
    if not setup_bot_menu():
        warn("меню команд не настроено — бот продолжит работу")

    offset = 0
    poll_timeout = max(1, TG_POLL_TIMEOUT)
    while True:
        try:
            updates = tg_call(
                "getUpdates",
                {
                    "offset": offset,
                    "timeout": poll_timeout,
                    "allowed_updates": json.dumps(["message", "callback_query"]),
                },
                timeout=poll_timeout + TG_CONNECT_TIMEOUT + 15,
            )
        except TelegramError as exc:
            error(f"Telegram getUpdates: {exc}")
            if once:
                return 1
            time.sleep(3)
            continue
        except requests.RequestException as exc:
            error(f"сеть недоступна: {exc}")
            if once:
                return 1
            time.sleep(5)
            continue

        if not updates:
            if once:
                log("Новых обновлений нет")
                return 0
            continue

        for update in updates:
            offset = max(offset, update["update_id"] + 1)
            # защита от повторной обработки одного и того же апдейта
            if update["update_id"] in _seen_updates:
                continue
            _seen_updates.add(update["update_id"])
            callback = update.get("callback_query")
            if callback:
                try:
                    handle_callback(callback, storage)
                except Exception as exc:
                    error(f"сбой обработки кнопки: {exc}")
                continue
            message = update.get("message")
            if message:
                try:
                    handle_message(message, storage, verbose)
                except Exception as exc:
                    error(f"сбой обработки сообщения: {exc}")

        if once:
            log(f"Обработано обновлений: {len(updates)}")
            return 0



# ============================================================
#  ТОЧКА ВХОДА
# ============================================================
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Telegram-бот: разбор объявлений av.by и Kufar")
    parser.add_argument("--photo-storage", choices=list(STORAGE_CHOICES),
                        default=PHOTO_STORAGE, help="где хранить папки автомобилей")
    parser.add_argument("--once", action="store_true",
                        help="обработать накопившиеся сообщения и выйти")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="DEBUG-логи (чат, разбор, damage, отправка карточки)",
    )
    parser.add_argument(
        "--test-llm",
        action="store_true",
        help="проверить подключение GLM/OpenRouter и выйти",
    )
    args = parser.parse_args(argv)

    if args.test_llm:
        from damage_llm import test_llm_connection

        result = test_llm_connection()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok") else 1

    return run_bot(args.photo_storage, args.verbose, args.once)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("\nОстановлено.")
        sys.exit(130)
    finally:
        release_instance_lock()
