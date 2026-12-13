import os
import re
import time
import requests
from bs4 import BeautifulSoup
import sys
from datetime import datetime
from urllib.parse import urlparse
from PySide6.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout,
    QHBoxLayout, QTextEdit
)
from PySide6.QtWebEngineCore import QWebEngineSettings, QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtCore import QUrl, QThread, Signal
from PySide6.QtGui import QFont

from openpyxl import Workbook, load_workbook

# ============================================================
#  НАСТРОЙКИ
# ============================================================
log_window = None
result_window = None
EXCEL_PATH = "avby_parsed.xlsx"
IMAGES_DIR = "images"
MIN_PHOTO_SIZE = 25 * 1024          # 50 КБ — минимальный размер фото
MAX_PHOTO_SIZE = 15 * 1024 * 1024   # 15 МБ — максимальный размер фото (защита)

# ============================================================
#  ЛОГ
# ============================================================
def log(msg: str):
    global log_window
    print(msg)
    if log_window is not None:
        log_window.append(msg)

def warn(msg: str):
    log(f"[WARN] {msg}")

def error(msg: str):
    log(f"[ERROR] {msg}")

# ============================================================
#  СВОЯ СТРАНИЦА БРАУЗЕРА (игнорирует ошибки SSL)
# ============================================================
class NoSSLErrorPage(QWebEnginePage):
    def certificateError(self, error):
        warn(f"SSL-ошибка проигнорирована: {error.description()} — {error.url().toString()}")
        return True

# ============================================================
#  ПОТОК ДЛЯ СКАЧИВАНИЯ ФОТО
# ============================================================
class PhotoDownloader(QThread):
    finished = Signal(list)

    def __init__(self, urls: list):
        super().__init__()
        self.urls = urls

    def run(self):
        local_paths = []
        if not self.urls:
            self.finished.emit(local_paths)
            return

        base = os.path.dirname(os.path.abspath(__file__))
        images_dir = os.path.join(base, IMAGES_DIR)
        os.makedirs(images_dir, exist_ok=True)

        prefix = f"card_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://av.by/",
        }

        for idx, url in enumerate(self.urls, 1):
            try:
                path_part = urlparse(url).path
                ext = os.path.splitext(path_part)[1].lower()
                if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"):
                    ext = ".jpg"

                filename = f"{prefix}_{idx:02d}{ext}"
                abs_path = os.path.join(images_dir, filename)
                rel_path = os.path.join(IMAGES_DIR, filename).replace("\\", "/")

                # Уже скачано ранее и размер достаточный — пропускаем
                if os.path.exists(abs_path):
                    existing_size = os.path.getsize(abs_path)
                    if existing_size >= MIN_PHOTO_SIZE:
                        local_paths.append(rel_path)
                        continue
                    else:
                        os.remove(abs_path)  # слишком маленький — перекачаем

                r = requests.get(url, headers=headers, timeout=10, stream=True, verify=False)
                if r.status_code != 200:
                    warn(f"Фото {idx}: HTTP {r.status_code} — {url}")
                    continue

                # Скачиваем с контролем максимального размера
                with open(abs_path, "wb") as f:
                    downloaded = 0
                    for chunk in r.iter_content(chunk_size=8192):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_PHOTO_SIZE:
                            warn(f"Фото {idx}: превышен лимит {MAX_PHOTO_SIZE // (1024*1024)} МБ")
                            f.close()
                            os.remove(abs_path)
                            break
                        f.write(chunk)

                # Проверка минимального размера
                if not os.path.exists(abs_path):
                    continue
                size = os.path.getsize(abs_path)
                if size < MIN_PHOTO_SIZE:
                    warn(f"Фото {idx}: слишком маленькое ({size//1024} КБ < {MIN_PHOTO_SIZE//1024} КБ), удаляю")
                    os.remove(abs_path)
                    continue

                local_paths.append(rel_path)
                log(f"  📷 [{idx}/{len(self.urls)}] {filename} ({size//1024} КБ)")

            except Exception as e:
                warn(f"Фото {idx}: ошибка {e}")
                # Если файл частично записан — удаляем
                try:
                    if 'abs_path' in locals() and os.path.exists(abs_path):
                        os.remove(abs_path)
                except Exception:
                    pass

        self.finished.emit(local_paths)

# ============================================================
#  ПАРСИНГ ХАРАКТЕРИСТИК
# ============================================================
def parse_characteristics_block(soup):
    log("Парсинг характеристик...")
    result = {
        "year": None, "gearbox": None, "engine_volume": None, "engine_type": None,
        "mileage": None, "body": None, "drive": None, "color": None,
        "power_hp": None, "fuel_consumption": None,
    }
    params = soup.find("div", class_="card__params")
    if params:
        text = params.get_text(" ", strip=True).lower()
        m = re.search(r"(\d{4})\s*г", text)
        if m: result["year"] = int(m.group(1))
        m = re.search(r"(\d,\d)\s*л", text)
        if m: result["engine_volume"] = float(m.group(1).replace(",", "."))
        m = re.search(r"(\d[\d\s ]*)\s*км", text)
        if m: result["mileage"] = int(m.group(1).replace(" ", "").replace(" ", ""))
        for g in ["механика", "автомат", "робот", "вариатор", "dsg"]:
            if g in text:
                result["gearbox"] = g
                break
        if "бензин" in text: result["engine_type"] = "бензин"
        if "дизель" in text: result["engine_type"] = "дизель"
        if "гибрид" in text: result["engine_type"] = "гибрид"
    desc = soup.find("div", class_="card__description")
    if desc:
        text = desc.get_text(" ", strip=True).lower()
        for b in ["седан", "универсал", "купе", "лифтбек", "хэтчбек", "другой"]:
            if b in text:
                result["body"] = b
                break
        for d in ["передний привод", "задний привод", "полный привод"]:
            if d in text:
                result["drive"] = d
                break
        for c in ["белый", "черный", "чёрный", "серый", "синий", "красный", "серебристый", "другой"]:
            if c in text:
                result["color"] = c
                break
    mod = soup.find("div", class_="card__modification")
    if mod:
        text = mod.get_text(" ", strip=True).lower()
        m = re.search(r"(\d+)\s*л\.с", text)
        if m: result["power_hp"] = int(m.group(1))
        m = re.search(r"расход\s*(\d+,\d+|\d+)", text)
        if m: result["fuel_consumption"] = float(m.group(1).replace(",", "."))
    return result

# ============================================================
#  КУРС USD НБРБ
# ============================================================
usd_rate_cache = None

def get_usd_rate():
    global usd_rate_cache
    if usd_rate_cache is not None:
        return usd_rate_cache
    try:
        url = "https://api.nbrb.by/exrates/rates/431"
        r = requests.get(url, timeout=3, verify=False)
        data = r.json()
        rate = float(data["Cur_OfficialRate"])
        usd_rate_cache = rate
        log(f"[КУРС НБРБ] 1 USD = {rate} BYN")
        return rate
    except Exception as e:
        warn(f"Не удалось получить курс НБРБ: {e}, fallback 2.81")
        usd_rate_cache = 2.81
        return usd_rate_cache

# ============================================================
#  ПАРСИНГ ЦЕНЫ USD
# ============================================================
def parse_price_usd(soup):
    tag = soup.find("button", class_="card__price-button")
    if not tag:
        warn("Цена BYN не найдена")
        return None
    text = tag.get_text(" ", strip=True)
    match = re.search(r'([\d\s\u00A0]+)', text)
    if not match:
        return None
    price_str = re.sub(r'[\s\u00A0]', '', match.group(1))
    try:
        price_byn = int(price_str)
        usd_rate = get_usd_rate()
        return int(price_byn / usd_rate)
    except Exception as e:
        warn(f"Ошибка конвертации цены: {e}")
        return None

# ============================================================
#  ПАРСИНГ СРЕДНЕЙ ЦЕНЫ USD
# ============================================================
def parse_market_price(soup):
    block = soup.find("div", class_="featured__price-value")
    if not block:
        return None
    text = block.get_text(" ", strip=True)
    match = re.search(r'([\d\s]+)\s*\$', text)
    if match:
        price_str = re.sub(r'\s', '', match.group(1))
        try:
            return int(price_str)
        except Exception:
            pass
    return None

# ============================================================
#  СБОР ССЫЛОК НА ФОТО
# ============================================================
def collect_photos(soup) -> list:
    photos, seen = [], set()
    for tag, cls in [("div", "gallery"), ("div", "card__gallery"), ("div", "gallery__list"), ("ul", "gallery__thumbnails")]:
        block = soup.find(tag, class_=cls)
        if not block: continue
        for img in block.find_all("img"):
            src = img.get("src") or img.get("data-src") or img.get("data-original") or ""
            if not src: continue
            if src.startswith("//"): src = "https:" + src
            elif src.startswith("/"): src = "https://cars.av.by" + src
            if src and src not in seen:
                seen.add(src)
                photos.append(src)
    if not photos:
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src") or ""
            if not src: continue
            if src.startswith("//"): src = "https:" + src
            elif src.startswith("/"): src = "https://cars.av.by" + src
            if ("av.by" in src or "avcdn" in src) and src not in seen:
                seen.add(src)
                photos.append(src)
    return photos

# ============================================================
#  ПАРСИНГ HTML
# ============================================================
def parse_avby_soup(soup) -> dict:
    title = soup.find("title").text.strip() if soup.find("title") else None
    price_usd = parse_price_usd(soup)
    market_price = parse_market_price(soup)
    brand = model = generation = None
    breadcrumb = soup.find("div", class_="breadcrumb")
    if breadcrumb:
        items = breadcrumb.find_all("span", class_="link-text")
        if len(items) >= 2: brand = items[1].get_text(strip=True)
        if len(items) >= 3: model = items[2].get_text(strip=True)
        if len(items) >= 4: generation = items[3].get_text(strip=True)
    desc_tag = soup.find("div", class_="card__comment-text")
    description = desc_tag.text.strip() if desc_tag else ""
    char_data = parse_characteristics_block(soup)
    photo_urls = collect_photos(soup)
    return {
        "title": title, "brand": brand, "model": model, "generation": generation,
        "price_usd": price_usd, "market_price_usd": market_price,
        "description": description, "photos": photo_urls, **char_data
    }

# ============================================================
#  ЗАПИСЬ В EXCEL
# ============================================================
EXCEL_COLUMNS = [
    "Дата", "Марка", "Модель", "Поколение",
    "Год", "Двигатель (л)", "Тип двигателя", "Мощность (л.с.)",
    "Коробка", "Привод", "Кузов", "Цвет",
    "Расход (л/100км)", "Пробег (км)",
    "Цена объявления ($)", "Средняя цена ($)", "Разница ($)",
    "Описание", "Фото (локальные пути)"
]

def save_to_excel(parsed_data: dict, local_photos: list):
    price_usd = parsed_data.get("price_usd") or 0
    market_price = parsed_data.get("market_price_usd") or 0
    diff = (market_price - price_usd) if (price_usd and market_price) else ""
    photos_str = " | ".join(local_photos)

    row = [
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        parsed_data.get("brand") or "", parsed_data.get("model") or "", parsed_data.get("generation") or "",
        parsed_data.get("year") or "", parsed_data.get("engine_volume") or "",
        parsed_data.get("engine_type") or "", parsed_data.get("power_hp") or "",
        parsed_data.get("gearbox") or "", parsed_data.get("drive") or "",
        parsed_data.get("body") or "", parsed_data.get("color") or "",
        parsed_data.get("fuel_consumption") or "", parsed_data.get("mileage") or "",
        price_usd or "", market_price or "", diff,
        parsed_data.get("description") or "", photos_str
    ]
    try:
        if os.path.exists(EXCEL_PATH):
            wb = load_workbook(EXCEL_PATH)
            ws = wb.active
        else:
            wb = Workbook()
            ws = wb.active
            ws.title = "av.by"
            ws.append(EXCEL_COLUMNS)
        ws.append(row)
        wb.save(EXCEL_PATH)
        log(f"[EXCEL] Записано в {EXCEL_PATH}")
    except Exception as e:
        error(f"Не удалось записать в Excel: {e}")

# ============================================================
#  ВЫВОД РЕЗУЛЬТАТА
# ============================================================
photo_downloader = None

def analyze_html_string(html, result_window):
    soup = BeautifulSoup(html, "lxml")
    parsed_data = parse_avby_soup(soup)

    if not parsed_data.get("brand") or not parsed_data.get("model"):
        result_window.clear()
        result_window.append(f"<span style='color:#cc0000; font-weight:bold;'>[ОШИБКА] Не удалось определить марку и модель.</span>")
        return

    photos = parsed_data.get("photos", [])

    if photos:
        result_window.clear()
        result_window.append(f"<b>Скачивание фотографий ({len(photos)} шт.)...</b><br>")
        global photo_downloader
        photo_downloader = PhotoDownloader(photos)

        def on_photos_downloaded(local_photos):
            save_to_excel(parsed_data, local_photos)
            show_analysis_result(parsed_data, local_photos, result_window)

        photo_downloader.finished.connect(on_photos_downloaded)
        photo_downloader.start()
    else:
        save_to_excel(parsed_data, [])
        show_analysis_result(parsed_data, [], result_window)

def show_analysis_result(parsed_data, local_photos, result_window):
    result_window.clear()
    title = f"{parsed_data.get('brand','')} {parsed_data.get('model','')} {parsed_data.get('generation','')}".strip()
    price_usd = parsed_data.get("price_usd")
    market_price = parsed_data.get("market_price_usd")

    result_window.append(f"<span style='font-size:18px; font-weight:bold;'>{title}</span><br><br>")
    result_window.append("<span style='font-size:14px; font-weight:bold;'>💰 Цены</span><br>")
    result_window.append(f"- Цена в объявлении: {price_usd if price_usd else 'не найдена'} $<br>")
    result_window.append(f"- Средняя цена: {market_price if market_price else 'не найдена'} $<br>")
    if price_usd and market_price:
        result_window.append(f"- Разница: {market_price - price_usd:+d} $<br>")
    result_window.append("<br>")

    result_window.append("<span style='font-size:14px; font-weight:bold;'>⚙ Технические данные</span><br>")
    result_window.append(f"- Год: {parsed_data.get('year')}<br>")
    result_window.append(f"- Двигатель: {parsed_data.get('engine_volume')} л, {parsed_data.get('engine_type')}<br>")
    result_window.append(f"- Мощность: {parsed_data.get('power_hp')} л.с.<br>")
    result_window.append(f"- Коробка: {parsed_data.get('gearbox')}<br>")
    result_window.append(f"- Привод: {parsed_data.get('drive')}<br>")
    result_window.append(f"- Кузов: {parsed_data.get('body')}<br>")
    result_window.append(f"- Цвет: {parsed_data.get('color')}<br>")
    result_window.append(f"- Расход: {parsed_data.get('fuel_consumption')} л/100 км<br>")
    result_window.append(f"- Пробег: {parsed_data.get('mileage')} км<br><br>")

    result_window.append(f"<span style='font-size:14px; font-weight:bold;'>📷 Фото сохранено: {len(local_photos)} → {IMAGES_DIR}/</span><br>")
    for p in local_photos:
        result_window.append(f"- {p}<br>")
    result_window.append("<br>")

    if parsed_data.get("description"):
        result_window.append("<span style='font-size:14px; font-weight:bold;'>📝 Описание</span><br>")
        result_window.append(f"{parsed_data.get('description')}<br>")

    result_window.append("<br><span style='color:#00aa00; font-weight:bold;'>[EXCEL] Записано в avby_parsed.xlsx</span>")

# ============================================================
#  GUI
# ============================================================
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AV.BY Парсер")

        btn_parse = QPushButton("Парсер")
        btn_parse.setFont(QFont("Arial", 12))
        btn_parse.clicked.connect(self.parse_current_page)

        self.browser = QWebEngineView()
        self.page = NoSSLErrorPage(self.browser)
        self.browser.setPage(self.page)

        self.browser.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        self.browser.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        self.browser.settings().setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        self.browser.settings().setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        self.browser.settings().setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
        self.browser.load(QUrl("https://av.by"))

        self.result_window = QTextEdit()
        self.result_window.setReadOnly(True)
        self.result_window.setFont(QFont("Consolas", 10))
        self.result_window.setAcceptRichText(True)

        h = QHBoxLayout()
        h.addWidget(self.browser, stretch=64)
        h.addWidget(self.result_window, stretch=36)

        v = QVBoxLayout()
        v.addWidget(btn_parse)
        v.addLayout(h)
        self.setLayout(v)
        self.resize(1400, 800)

        global log_window, result_window
        log_window = self.result_window
        result_window = self.result_window

    def parse_current_page(self):
        def callback(html):
            if html:
                analyze_html_string(html, self.result_window)
            else:
                self.result_window.setText("Не удалось получить HTML со страницы")
        self.browser.page().runJavaScript("document.documentElement.outerHTML;", callback)

# ============================================================
#  ТОЧКА ВХОДА
# ============================================================
if __name__ == "__main__":
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--enable-gpu --ignore-gpu-blocklist "
        "--ignore-certificate-errors --log-level=3"
    )
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())