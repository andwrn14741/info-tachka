import os
import re
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from urllib.parse import urlparse
from openpyxl import Workbook, load_workbook
from curl_cffi import requests as cffi_requests

# ============================================================
#  НАСТРОЙКИ
# ============================================================
INPUT_EXCEL = "avby_listings.xlsx"
FILTERED_EXCEL = "avby_filtered.xlsx"
OUTPUT_EXCEL = "avby_parsed.xlsx"
IMAGES_DIR = "images_4k$"

MIN_PHOTO_SIZE = 50 * 1024
MAX_PHOTO_SIZE = 15 * 1024 * 1024
MAX_PRICE_USD = 4000

# Ускорение фильтрации:
FILTER_WORKERS = 6               # количество потоков для быстрого парсинга
FILTER_BATCH_SIZE = 50           # сохранять в Excel раз в 50 записей
FILTER_MIN_DELAY = 0.5           # мин. пауза внутри потока
FILTER_MAX_DELAY = 1.5           # макс. пауза внутри потока

# Пауза для скачивания фото (медленнее, чтобы не банили)
PHOTO_DELAY = 1.5

# Замок для записи в Excel и общий лог
excel_lock = threading.Lock()
log_lock = threading.Lock()
stop_event = threading.Event()

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def log(msg: str, flush: bool = True):
    with log_lock:
        print(msg, flush=flush)


def warn(msg: str):
    log(f"[WARN] {msg}")


def error(msg: str):
    log(f"[ERROR] {msg}")


# ============================================================
#  ЧТЕНИЕ ССЫЛОК
# ============================================================
def read_urls_from_excel(filepath: str, column_hint: str = "url") -> list:
    if not os.path.exists(filepath):
        error(f"Файл {filepath} не найден!")
        return []
    urls = []
    try:
        wb = load_workbook(filepath, read_only=True)
        ws = wb.active
        url_col_idx = 0
        for row in ws.iter_rows(min_row=1, max_row=1):
            for idx, cell in enumerate(row):
                if cell.value and isinstance(cell.value, str) and column_hint in cell.value.lower():
                    url_col_idx = idx
                    break
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or len(row) <= url_col_idx:
                continue
            val = row[url_col_idx]
            if val and isinstance(val, str) and val.startswith("http"):
                urls.append(val.strip())
        wb.close()
    except Exception as e:
        error(f"Ошибка чтения {filepath}: {e}")
    return list(dict.fromkeys(urls))


# ============================================================
#  КУРС USD
# ============================================================
usd_rate_cache = None
usd_lock = threading.Lock()

def get_usd_rate():
    global usd_rate_cache
    with usd_lock:
        if usd_rate_cache is not None:
            return usd_rate_cache
    try:
        r = cffi_requests.get("https://api.nbrb.by/exrates/rates/431",
                              timeout=5, verify=False, impersonate="chrome120")
        rate = float(r.json()["Cur_OfficialRate"])
    except Exception as e:
        warn(f"Курс НБРБ недоступен: {e}, fallback 2.81")
        rate = 2.81
    with usd_lock:
        usd_rate_cache = rate
    return rate


# ============================================================
#  ПАРСИНГ (базовый, без фото)
# ============================================================
def parse_characteristics_block(soup):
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


def parse_price_usd(soup):
    tag = soup.find("button", class_="card__price-button")
    if not tag: return None
    text = tag.get_text(" ", strip=True)
    match = re.search(r'([\d\s\u00A0]+)', text)
    if not match: return None
    try:
        price_byn = int(re.sub(r'[\s\u00A0]', '', match.group(1)))
        return int(price_byn / get_usd_rate())
    except:
        return None


def parse_market_price(soup):
    block = soup.find("div", class_="featured__price-value")
    if not block: return None
    text = block.get_text(" ", strip=True)
    match = re.search(r'([\d\s]+)\s*\$', text)
    if match:
        try:
            return int(re.sub(r'\s', '', match.group(1)))
        except:
            pass
    return None


def parse_page_basic(url: str) -> dict:
    try:
        r = cffi_requests.get(
            url, headers={"Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8"},
            timeout=15, verify=False, impersonate="chrome120"
        )
        if r.status_code != 200:
            return {"url": url, "error": f"HTTP {r.status_code}"}
        soup = BeautifulSoup(r.text, "lxml")
    except Exception as e:
        return {"url": url, "error": f"network: {e}"}

    brand = model = generation = None
    breadcrumb = soup.find("div", class_="breadcrumb")
    if breadcrumb:
        items = breadcrumb.find_all("span", class_="link-text")
        if len(items) >= 2: brand = items[1].get_text(strip=True)
        if len(items) >= 3: model = items[2].get_text(strip=True)
        if len(items) >= 4: generation = items[3].get_text(strip=True)

    if not brand or not model:
        return {"url": url, "error": "no_brand_model"}

    price_usd = parse_price_usd(soup)
    market_price = parse_market_price(soup)
    char_data = parse_characteristics_block(soup)
    desc_tag = soup.find("div", class_="card__comment-text")
    description = desc_tag.text.strip() if desc_tag else ""

    return {
        "url": url, "error": None,
        "brand": brand, "model": model, "generation": generation,
        "price_usd": price_usd, "market_price_usd": market_price,
        "description": description,
        **char_data
    }


# ============================================================
#  ФОТО
# ============================================================
THUMBNAIL_MARKERS = ("thumb", "preview", "_s.", "_xs.", "_m.", "thumbnail", "/s/", "/xs/")

def is_thumbnail(url: str) -> bool:
    lower = url.lower()
    return any(marker in lower for marker in THUMBNAIL_MARKERS)


def collect_photos(soup) -> list:
    photos, seen = [], set()
    for tag, cls in [("div", "gallery"), ("div", "card__gallery"), ("div", "gallery__list"),
                     ("ul", "gallery__thumbnails")]:
        block = soup.find(tag, class_=cls)
        if not block: continue
        for img in block.find_all("img"):
            src = img.get("data-src") or img.get("data-original") or ""
            if not src:
                srcset = img.get("srcset") or ""
                if srcset: src = srcset.split(",")[0].strip().split(" ")[0]
            if not src: src = img.get("src") or ""
            if not src or src.startswith("data:"): continue
            if src.startswith("//"): src = "https:" + src
            elif src.startswith("/"): src = "https://cars.av.by" + src
            if src not in seen:
                seen.add(src)
                photos.append(src)
    if not photos:
        for img in soup.find_all("img"):
            src = img.get("data-src") or img.get("src") or ""
            if not src or src.startswith("data:"): continue
            if src.startswith("//"): src = "https:" + src
            elif src.startswith("/"): src = "https://cars.av.by" + src
            if ("av.by" in src or "avcdn" in src) and src not in seen:
                seen.add(src)
                photos.append(src)
    return photos


def download_photos(urls: list, prefix: str) -> list:
    local_paths = []
    if not urls: return local_paths

    base = os.path.dirname(os.path.abspath(__file__))
    images_dir = os.path.join(base, IMAGES_DIR)
    os.makedirs(images_dir, exist_ok=True)

    for idx, url in enumerate(urls, 1):
        try:
            if url.startswith("data:") or is_thumbnail(url):
                continue

            path_part = urlparse(url).path
            ext = os.path.splitext(path_part)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"):
                ext = ".jpg"

            filename = f"{prefix}_{idx:02d}{ext}"
            abs_path = os.path.join(images_dir, filename)
            rel_path = os.path.join(IMAGES_DIR, filename).replace("\\", "/")

            if os.path.exists(abs_path) and os.path.getsize(abs_path) >= MIN_PHOTO_SIZE:
                local_paths.append(rel_path)
                continue

            r = cffi_requests.get(url, timeout=15, stream=True, verify=False, impersonate="chrome120")
            if r.status_code != 200:
                continue

            with open(abs_path, "wb") as f:
                downloaded = 0
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        downloaded += len(chunk)
                        if downloaded > MAX_PHOTO_SIZE:
                            f.close()
                            os.remove(abs_path)
                            break
                        f.write(chunk)

            if not os.path.exists(abs_path): continue
            size = os.path.getsize(abs_path)
            if size < MIN_PHOTO_SIZE:
                os.remove(abs_path)
                continue

            local_paths.append(rel_path)
        except Exception:
            pass
    return local_paths


# ============================================================
#  EXCEL — ФИЛЬТР (этап 1)
# ============================================================
FILTERED_COLUMNS = [
    "Дата", "Ссылка", "Марка", "Модель", "Поколение",
    "Год", "Двигатель (л)", "Тип двигателя", "Мощность (л.с.)",
    "Коробка", "Привод", "Кузов", "Цвет",
    "Расход (л/100км)", "Пробег (км)",
    "Цена объявления ($)", "Средняя цена ($)", "Разница ($)",
    "Описание",
]

def ensure_filtered_workbook():
    if os.path.exists(FILTERED_EXCEL):
        wb = load_workbook(FILTERED_EXCEL)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "filtered"
        ws.append(FILTERED_COLUMNS)
    return wb, ws

def append_filtered_batch(rows: list):
    """Атомарно дописывает пачку строк в filtered.xlsx."""
    with excel_lock:
        try:
            wb, ws = ensure_filtered_workbook()
            for data in rows:
                price_usd = data.get("price_usd") or 0
                market_price = data.get("market_price_usd") or 0
                diff = (market_price - price_usd) if (price_usd and market_price) else ""
                ws.append([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    data.get("url") or "",
                    data.get("brand") or "", data.get("model") or "", data.get("generation") or "",
                    data.get("year") or "", data.get("engine_volume") or "",
                    data.get("engine_type") or "", data.get("power_hp") or "",
                    data.get("gearbox") or "", data.get("drive") or "",
                    data.get("body") or "", data.get("color") or "",
                    data.get("fuel_consumption") or "", data.get("mileage") or "",
                    price_usd or "", market_price or "", diff,
                    data.get("description") or "",
                ])
            wb.save(FILTERED_EXCEL)
        except Exception as e:
            error(f"Ошибка записи в {FILTERED_EXCEL}: {e}")


def read_filtered_excel() -> list:
    if not os.path.exists(FILTERED_EXCEL):
        return []
    try:
        wb = load_workbook(FILTERED_EXCEL, read_only=True)
        ws = wb.active
        rows = []
        headers = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or not row[1]:
                continue
            rows.append(dict(zip(headers, row)))
        wb.close()
        return rows
    except Exception as e:
        error(f"Не удалось прочитать {FILTERED_EXCEL}: {e}")
        return []


# ============================================================
#  EXCEL — ФИНАЛ (этап 2)
# ============================================================
FINAL_COLUMNS = FILTERED_COLUMNS + ["Фото (локальные пути)"]

def append_final_row(row_data: dict, local_photos: list):
    with excel_lock:
        try:
            if os.path.exists(OUTPUT_EXCEL):
                wb = load_workbook(OUTPUT_EXCEL)
                ws = wb.active
            else:
                wb = Workbook()
                ws = wb.active
                ws.title = "av.by"
                ws.append(FINAL_COLUMNS)

            ws.append([
                row_data.get("Дата") or "",
                row_data.get("Ссылка") or "",
                row_data.get("Марка") or "", row_data.get("Модель") or "", row_data.get("Поколение") or "",
                row_data.get("Год") or "", row_data.get("Двигатель (л)") or "",
                row_data.get("Тип двигателя") or "", row_data.get("Мощность (л.с.)") or "",
                row_data.get("Коробка") or "", row_data.get("Привод") or "",
                row_data.get("Кузов") or "", row_data.get("Цвет") or "",
                row_data.get("Расход (л/100км)") or "", row_data.get("Пробег (км)") or "",
                row_data.get("Цена объявления ($)") or "", row_data.get("Средняя цена ($)") or "",
                row_data.get("Разница ($)") or "",
                row_data.get("Описание") or "",
                " | ".join(local_photos),
            ])
            wb.save(OUTPUT_EXCEL)
        except Exception as e:
            error(f"Ошибка записи в {OUTPUT_EXCEL}: {e}")


# ============================================================
#  ЭТАП 1: МНОГОПОТОЧНЫЙ ФИЛЬТР
# ============================================================
def stage1_filter():
    log("=" * 60)
    log(f"  ЭТАП 1: МНОГОПОТОЧНЫЙ ФИЛЬТР (≤ {MAX_PRICE_USD} $)")
    log(f"  Потоков: {FILTER_WORKERS} | Батч: {FILTER_BATCH_SIZE}")
    log("=" * 60)

    start_time = time.time()
    get_usd_rate()
    log(f"[ВРЕМЯ] Получение курса: {time.time() - start_time:.1f} сек")

    urls = read_urls_from_excel(INPUT_EXCEL)
    if not urls:
        log("[!] Ссылки не найдены.")
        return

    log(f"Найдено уникальных ссылок: {len(urls)}")
    log(f"Ожидаемое время при {FILTER_WORKERS} потоках: ~{len(urls) * 1.0 / FILTER_WORKERS / 60:.0f} мин\n")

    if os.path.exists(FILTERED_EXCEL):
        try:
            os.remove(FILTERED_EXCEL)
            log(f"[INFO] Старый {FILTERED_EXCEL} удалён — начинаем заново.\n")
        except Exception as e:
            warn(f"Не удалось удалить старый {FILTERED_EXCEL}: {e}")

    success = 0
    skipped = 0
    failed = 0
    processed = 0
    batch = []  # накопитель для записи

    # Функция для одного потока (с паузой внутри)
    def worker(url: str) -> dict:
        if stop_event.is_set():
            return {"url": url, "error": "stopped"}
        result = parse_page_basic(url)
        # Случайная пауза внутри потока — важно, чтобы не банили
        time.sleep(random.uniform(FILTER_MIN_DELAY, FILTER_MAX_DELAY))
        return result

    with ThreadPoolExecutor(max_workers=FILTER_WORKERS) as executor:
        futures = {executor.submit(worker, url): url for url in urls}
        try:
            for future in as_completed(futures):
                if stop_event.is_set():
                    break
                url = futures[future]
                processed += 1
                try:
                    data = future.result(timeout=30)
                except Exception as e:
                    log(f"[{processed}/{len(urls)}] ❌ {url} — {e}")
                    failed += 1
                    continue

                if data.get("error"):
                    log(f"[{processed}/{len(urls)}] ❌ {url} — {data['error']}")
                    failed += 1
                else:
                    price = data.get("price_usd")
                    if price is None:
                        log(f"[{processed}/{len(urls)}] ⏭ {url} — цена не определена")
                        skipped += 1
                    elif price > MAX_PRICE_USD:
                        log(f"[{processed}/{len(urls)}] ⏭ {url} — {price} $ > {MAX_PRICE_USD} $")
                        skipped += 1
                    else:
                        batch.append(data)
                        success += 1
                        log(f"[{processed}/{len(urls)}] ✅ {data.get('brand')} {data.get('model')} | {price} $")

                # Пакетная запись в Excel — раз в FILTER_BATCH_SIZE
                if len(batch) >= FILTER_BATCH_SIZE:
                    append_filtered_batch(batch)
                    log(f"  💾 Записано в Excel: {len(batch)} (всего сохранено: {success})")
                    batch.clear()

        except KeyboardInterrupt:
            log("\n[!] Прерывание — останавливаем потоки...")
            stop_event.set()
            for f in futures:
                f.cancel()

    # Дописываем остаток
    if batch:
        append_filtered_batch(batch)
        log(f"  💾 Финальная запись: {len(batch)} (всего сохранено: {success})")

    elapsed = time.time() - start_time
    avg = elapsed / processed if processed else 0
    log("\n" + "=" * 60)
    log(f"ЭТАП 1 ЗАВЕРШЁН за {timedelta(seconds=int(elapsed))}")
    log(f"  ✅ Прошли фильтр: {success}")
    log(f"  ⏭ Пропущено: {skipped}")
    log(f"  ❌ Ошибок: {failed}")
    log(f"  ⚡ Средняя скорость: {avg:.2f} сек/объявление")
    log(f"  Файл: {FILTERED_EXCEL}")
    log("=" * 60 + "\n")


# ============================================================
#  ЭТАП 2: ФОТО
# ============================================================
def stage2_photos():
    log("=" * 60)
    log("  ЭТАП 2: СКАЧИВАНИЕ ФОТО")
    log("=" * 60)

    start_time = time.time()
    rows = read_filtered_excel()
    if not rows:
        log(f"[!] В {FILTERED_EXCEL} нет данных. Сначала запустите этап 1.")
        return

    log(f"К обработке: {len(rows)}\n")

    success = 0
    failed = 0

    for i, row in enumerate(rows, 1):
        url = row.get("Ссылка")
        if not url:
            continue
        if stop_event.is_set():
            break

        item_start = time.time()
        log(f"[{i}/{len(rows)}] {url}")

        try:
            r = cffi_requests.get(
                url, headers={"Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8"},
                timeout=20, verify=False, impersonate="chrome120"
            )
            if r.status_code != 200:
                log(f"  ❌ HTTP {r.status_code}")
                failed += 1
                continue
            soup = BeautifulSoup(r.text, "lxml")
        except Exception as e:
            log(f"  ❌ сеть: {e}")
            failed += 1
            continue

        photo_urls = collect_photos(soup)
        prefix = f"card_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i:04d}"
        local_photos = download_photos(photo_urls, prefix)

        append_final_row(row, local_photos)
        item_elapsed = time.time() - item_start
        log(f"  ✅ Фото: {len(local_photos)} | {item_elapsed:.1f} сек")
        success += 1

        time.sleep(PHOTO_DELAY)

    elapsed = time.time() - start_time
    log("\n" + "=" * 60)
    log(f"ЭТАП 2 ЗАВЕРШЁН за {timedelta(seconds=int(elapsed))}")
    log(f"  ✅ Обработано: {success}")
    log(f"  ❌ Ошибок: {failed}")
    log(f"  Файл: {OUTPUT_EXCEL}")
    log("=" * 60)


# ============================================================
#  ГЛАВНОЕ МЕНЮ
# ============================================================
def main():
    log("=" * 60)
    log("  AV.BY ПАРСЕР — 2 ЭТАПА")
    log("=" * 60)
    log("  1 — Этап 1: фильтр цен (быстро, многопоточно)")
    log("  2 — Этап 2: скачать фото")
    log("  3 — Оба этапа")
    log("  0 — Выход")
    log("=" * 60)

    try:
        choice = input("\nВыбор: ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if choice == "1":
        stage1_filter()
    elif choice == "2":
        stage2_photos()
    elif choice == "3":
        stage1_filter()
        stage2_photos()
    else:
        log("Выход.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("\n\nОстановлено пользователем.")
    except Exception as e:
        error(f"Критическая ошибка: {e}")