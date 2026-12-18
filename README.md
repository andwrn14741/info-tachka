# Разработка системы интеллектуальной оценки и рекомендаций для помощи в покупке и продаже автомобилей

Учебный проект (ГрГУ, специальность «Искусственный интеллект»): **Telegram-бот «ИнфоТачка»** разбирает объявления [av.by](https://av.by) и [Kufar](https://www.kufar.by), оценивает цену (CatBoost, при наличии модели), анализирует фото кузова (GLM vision), формирует рекомендацию. Дополнительно — **студия обучения** детектора коррозии YOLO (`rust_train_studio`).

**Репозиторий:** https://github.com/andwrn14741/info-tachka  

**Главный файл для запуска демонстрации:** `parser_app.py` (не `parser_console.py` и не `rust_train_studio.py`).

---

## Для преподавателя: проверка за 10 минут

| Шаг | Действие | Критерий успеха |
|-----|----------|-----------------|
| 1 | Python **3.10+**, git clone | В каталоге есть `parser_app.py`, `requirements.txt` |
| 2 | `python -m venv .venv` → `pip install -r requirements.txt` | Без ошибок установки |
| 3 | `copy .env.example .env` → вписать **2 строки** (см. ниже) | Файл `.env` создан |
| 4 | `python parser_app.py --test-llm` | В консоли JSON с `"ok": true` |
| 5 | `python parser_app.py` → в Telegram отправить **ссылку** на av.by | Бот отвечает карточкой объявления |

**Минимум в `.env` (без этого бот не стартует или нет анализа фото):**

```ini
TG_bot_api=ВАШ_ТОКЕН_ОТ_BotFather
llm_api=sk-or-v1-ВАШ_КЛЮЧ_OpenRouter
llm=z-ai/glm-5.3-flash
```

Токен бота: Telegram → [@BotFather](https://t.me/BotFather) → `/newbot`.  
Ключ LLM: регистрация на [OpenRouter](https://openrouter.ai/) → API Keys (или другой OpenAI-compatible провайдер — см. `llm_env.py`).

В репозитории **нет** файлов `.env`, весов нейросетей (`.pt`), тяжёлых датасетов и папки `parser2` — их нужно получить отдельно или обойтись без них (бот работает и без CatBoost/YOLO).

---

## Что нужно перед запуском

| Требование | Обязательно? | Зачем |
|------------|--------------|--------|
| Python **3.10+** | да | весь проект |
| **TG_bot_api** | да | Telegram Bot API |
| **llm_api** (+ модель `llm`) | да для анализа фото и вердикта | GLM vision и текст |
| Интернет | да | парсинг av.by/Kufar и API |
| Папка **parser2** с CatBoost | нет | блок «оценка цены» в карточке |
| **car_rust_hitl.pt** | нет* | только при `DAMAGE_BACKEND=yolo` |
| NVIDIA GPU | нет | ускоряет обучение YOLO, не нужна для бота |

\* По умолчанию `DAMAGE_BACKEND=glm` — локальные веса YOLO для бота **не требуются**.

---

## Быстрый старт (Windows)

Все команды — из **корня репозитория** (где лежит `parser_app.py`).

### 1. Клонирование

```powershell
git clone https://github.com/andwrn14741/info-tachka.git
cd info-tachka
```

### 2. Виртуальное окружение

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Если PowerShell не даёт активировать venv:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

или в **cmd**: `\.venv\Scripts\activate.bat`

### 3. Файл настроек

```powershell
copy .env.example .env
```

Отредактируйте `.env`: как минимум `TG_bot_api`, `llm_api`, `llm` (см. таблицу выше).

### 4. Проверка LLM (без Telegram)

```powershell
python parser_app.py --test-llm
```

Ожидается вывод JSON с `"ok": true`. При `false` — ключ, баланс провайдера, имя модели, прокси/сеть.

### 5. Запуск бота

```powershell
python parser_app.py
```

В консоли: `Бот @... запущен`, в логе — `backend=glm`.

В Telegram: открыть бота → **Start** → отправить **одно сообщение** со ссылкой, например:

`https://cars.av.by/...` или объявление Kufar.

Разбор может занять **1–5 минут** (скачивание фото + до 12 кадров GLM).

Остановка: `Ctrl+C`.

**Не запускайте два экземпляра** с одним токеном — будет `Conflict` в Telegram. Второй процесс на той же машине блокируется портом `TG_LOCK_PORT` (по умолчанию `48731`).

### 6. Отладка одним проходом

```powershell
python parser_app.py --once --verbose
```

Обработает накопившиеся сообщения и выйдет; `--verbose` — подробные логи.

---

## Быстрый старт (Linux / macOS)

```bash
git clone https://github.com/andwrn14741/info-tachka.git
cd info-tachka
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# отредактировать .env
python parser_app.py --test-llm
python parser_app.py
```

---

## Запуск из PyCharm

1. **File → Open** — каталог `info-tachka`.  
2. **Settings → Project → Python Interpreter** — интерпретатор `.venv`.  
3. Установить зависимости: терминал PyCharm → `pip install -r requirements.txt`.  
4. Создать **Run Configuration**:  
   - Script path: `parser_app.py`  
   - Working directory: корень проекта  
   - Environment: опционально `python-dotenv` подхватывает `.env` автоматически через `load_env()` в `parser_app.py`  
5. Перед Run создать `.env` из `.env.example`.  
6. Для проверки API: arguments `--test-llm`.

---

## Настройки `.env` (шпаргалка)

Рекомендуемые значения (совпадают с `.env.example`):

```ini
DAMAGE_BACKEND=glm
DAMAGE_ANALYSIS_ENABLED=1
LISTING_VERDICT_ENABLED=1
DAMAGE_MAX_PHOTOS=12
DAMAGE_USE_HEURISTIC=0
DAMAGE_SKIP_INTERIOR=1
```

| Переменная | Значение | Эффект |
|------------|----------|--------|
| `DAMAGE_BACKEND` | `glm` | ржавчина по фото через vision-LLM (режим по умолчанию) |
| `DAMAGE_BACKEND` | `yolo` | нужен файл `car_rust_hitl.pt` в корне проекта |
| `LISTING_VERDICT_ENABLED` | `0` | без итогового текста LLM (быстрее, меньше API) |
| `DAMAGE_ANALYSIS_ENABLED` | `0` | только парсинг, без анализа кузова |
| `PARSER2_DIR` | путь | CatBoost: `avby_price_model.cbm` + `avby_price_model_features.json` |

Алиасы ключей LLM: `llm_api` = `DAMAGE_LLM_API_KEY`, `llm` = `DAMAGE_LLM_MODEL`. Логика: `llm_env.py`.

---

## Как пользоваться ботом (сценарий демонстрации)

1. Запустить `python parser_app.py`, дождаться строки о старте.  
2. В Telegram отправить ссылку на объявление.  
3. Дождаться карточки: характеристики, цена, блок повреждений, вердикт.  
4. Кнопки под карточкой: избранное, подсветка коррозии (если GLM нашёл зоны), ссылка на сайт.  
5. Подсветка — отдельные фото с прямоугольниками (не редактирует оригиналы на диске).

---

## Другие программы в репозитории

| Команда | Назначение | Нужно для зачёта? |
|---------|------------|-------------------|
| `python parser_app.py` | **основной бот** | **да** |
| `python rust_train_studio.py` | GUI разметки и обучения YOLO | нет (отдельная демонстрация) |
| `python parser_console.py` | Парсинг Excel → фото 4K | нет (подготовка данных) |
| `python scripts/run_glm_4k_pipeline.py` | CLI пайплайн GLM→YOLO | нет |

### Студия YOLO (`rust_train_studio.py`)

```powershell
python rust_train_studio.py
```

Требует PySide6 (уже в `requirements.txt`). Данные `images_4k$`, `datasets/` в git **не входят** — без них откроется интерфейс, но обучение не начнётся.

### Оценка цены CatBoost

В бот подключается автоматически, если найдены файлы:

- `PARSER2_DIR/avby_price_model.cbm`  
- `PARSER2_DIR/avby_price_model_features.json`  

По умолчанию `PARSER2_DIR` = каталог `parser2` **на уровень выше** репозитория (`../parser2`). Если модели нет — остальные функции бота работают; в карточке будет сообщение об отсутствии CatBoost.

---

## Структура проекта

```
parser_app.py           — Telegram-бот (ТОЧКА ВХОДА для демонстрации)
damage_analysis.py      — отчёт по повреждениям, подсветка
damage_llm.py           — GLM vision (боксы ржавчины)
listing_verdict.py      — итоговый вердикт LLM
catboost_insight.py     — NLP-флаги и CatBoost
kufar_listing.py        — разбор Kufar
parser_console.py       — пакетный парсер av.by → Excel/фото
rust_train_studio.py    — GUI HITL + обучение YOLO
glm_4k_train_pipeline.py — пайплайн разметки GLM и датасета
rust_hitl_core.py       — константы датасета, sync
scripts/                — вспомогательные CLI
docs/KURSOVAYA_ZAPISKA.md — пояснительная записка
.env.example            — шаблон настроек (скопировать в .env)
```

**Не коммитится** (см. `.gitignore`): `.env`, `.venv`, `.cache/`, `parsed_cars/`, `images_4k$/`, `datasets/`, `runs/`, `*.pt`.

---

## Типичные ошибки

| Сообщение / симптом | Решение |
|---------------------|---------|
| `не задан токен бота` | В `.env` задать `TG_bot_api` |
| `уже запущен другой экземпляр` | Закрыть второй `parser_app.py` или изменить `TG_LOCK_PORT` |
| `--test-llm` → нет ключа | Заполнить `llm_api` в `.env` |
| `Telegram не принял токен` | Проверить токен у BotFather, без пробелов |
| `Conflict` при сообщениях | Два процесса с одним токеном; оставить один |
| Долго «Анализирую кузов…» | Норма для GLM; уменьшить `DAMAGE_MAX_PHOTOS` |
| Нет блока CatBoost | Положить `parser2` или игнорировать (не критично) |
| Не качаются фото av.by | Сеть, проверить ссылку в браузере; `AVBY_VERIFY_SSL=0` в `.env` |
| Бот молчит | Убедиться, что процесс запущен; отправить именно **ссылку**, не скрин |

Подробные логи: `python parser_app.py --verbose`.

---

## Документация курсовой

- [docs/KURSOVAYA_ZAPISKA.md](docs/KURSOVAYA_ZAPISKA.md) — пояснительная записка  
- [STEP1_REPORT.md](STEP1_REPORT.md) — честные метрики YOLO, split по машинам  
- [docs/screenshots/README.md](docs/screenshots/README.md) — список скриншотов для записки  

---

## Зависимости

- [requirements.txt](requirements.txt) — основной набор (бот + студия + ML).  
- [requirements-gpu.txt](requirements-gpu.txt) — PyTorch с CUDA; установка: [scripts/install_torch_cuda.ps1](scripts/install_torch_cuda.ps1).

---

## Контакты и использование

Учебный проект. **Не публикуйте** в репозиторий `.env`, токены и ключи API. Для проверки преподаватель создаёт **собственного** бота и **собственный** ключ LLM.

При вопросах по запуску приложите вывод: `python parser_app.py --test-llm` и первые 20 строк после `python parser_app.py`.