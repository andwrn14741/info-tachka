# Разработка системы интеллектуальной оценки и рекомендаций для помощи в покупке и продаже автомобилей

Учебный проект (ГрГУ, ИИ): **Telegram-бот «ИнфоТачка»** разбирает объявления [av.by](https://av.by) и [Kufar](https://www.kufar.by), оценивает цену (CatBoost), анализирует фото кузова (GLM vision), формирует рекомендацию. Дополнительно — **студия обучения** детектора коррозии YOLO (`rust_train_studio`).

Репозиторий: https://github.com/andwrn14741/info-tachka

---

## Что нужно перед запуском

| Требование | Зачем |
|------------|--------|
| **Python 3.10+** | основной язык проекта |
| **Токен Telegram-бота** | `@BotFather` → переменная `TG_bot_api` |
| **Ключ OpenRouter (или другой OpenAI-compatible API)** | анализ фото и итоговый вердикт (`llm_api`) |
| Интернет | парсинг сайтов и запросы к API |

Опционально:

- папка **`parser2`** рядом с проектом или путь в `PARSER2_DIR` — файлы `avby_price_model.cbm` и `avby_price_model_features.json` (оценка цены CatBoost);
- файл **`car_rust_hitl.pt`** — только если включён `DAMAGE_BACKEND=yolo` или студия обучения;
- **NVIDIA GPU** — ускоряет обучение YOLO, для бота не обязательна.

---

## Быстрый старт (Windows, для проверки преподавателем)

Все команды — из **корня репозитория** (где лежит `parser_app.py`).

### 1. Клонирование

```powershell
git clone https://github.com/andwrn14741/info-tachka.git
cd info-tachka
```

### 2. Виртуальное окружение и зависимости

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Если PowerShell ругается на выполнение скриптов:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

или активируйте venv через `\.venv\Scripts\activate.bat` в cmd.

### 3. Настройка `.env`

```powershell
copy .env.example .env
```

Откройте `.env` в редакторе и **обязательно** заполните:

```ini
TG_bot_api=123456789:AAxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
llm_api=sk-or-v1-xxxxxxxx
llm=z-ai/glm-5.3-flash
```

Остальное можно оставить по умолчанию. Файл `.env` в git не попадает.

### 4. Проверка LLM (без Telegram)

```powershell
python parser_app.py --test-llm
```

Ожидается JSON с `"ok": true`. Если `ok: false` — проверьте ключ, баланс OpenRouter и имя модели.

### 5. Запуск бота

```powershell
python parser_app.py
```

В консоли должно появиться что-то вроде: `Бот @<имя> запущен`, `backend=glm`.

В Telegram откройте бота, нажмите **Start** и отправьте **ссылку** на объявление av.by или Kufar. Разбор занимает от десятков секунд до нескольких минут (зависит от числа фото и API).

**Важно:** не запускайте два экземпляра бота с одним токеном — Telegram выдаст конфликт. По умолчанию второй процесс блокируется портом `TG_LOCK_PORT`.

Остановка: `Ctrl+C`.

### 6. Режим «один проход» (для отладки)

```powershell
python parser_app.py --once
```

Обработает накопившиеся сообщения и завершится.

---

## Минимальная конфигурация `.env` (шпаргалка)

```ini
# Обязательно для бота с полным анализом
TG_bot_api=
llm_api=
llm=z-ai/glm-5.3-flash

# Рекомендуемые значения (уже в .env.example)
DAMAGE_BACKEND=glm
DAMAGE_ANALYSIS_ENABLED=1
LISTING_VERDICT_ENABLED=1
DAMAGE_MAX_PHOTOS=12
```

| Переменная | Значение | Смысл |
|------------|----------|--------|
| `DAMAGE_BACKEND` | `glm` | анализ ржавчины по фото через vision-LLM (без локальных весов YOLO) |
| `DAMAGE_BACKEND` | `yolo` | нужен файл `car_rust_hitl.pt` |
| `LISTING_VERDICT_ENABLED` | `0` | отключить итоговый текстовый вердикт (экономия API) |
| `DAMAGE_ANALYSIS_ENABLED` | `0` | только парсинг и карточка без анализа фото |

Алиасы LLM: вместо `llm_api` можно `DAMAGE_LLM_API_KEY`; модель — `DAMAGE_LLM_MODEL`. См. `llm_env.py`.

---

## Запуск других компонентов

### Студия разметки и обучения YOLO (окно PySide6)

```powershell
pip install -r requirements.txt
python rust_train_studio.py
```

Нужны каталоги с изображениями (`images_4k$`, датасет `datasets/car_rust_hitl`) — они **не в репозитории** (см. `.gitignore`). Для демонстрации UI студии достаточно запуска; обучение без данных не начнётся.

Пайплайн GLM→4K из командной строки:

```powershell
python scripts/run_glm_4k_pipeline.py --help
```

### Консольный парсер av.by (Excel + фото 4K)

```powershell
python parser_console.py
```

Интерактивное меню: фильтрация списка объявлений, загрузка фото в `images_4k$`. Нужен входной `avby_listings.xlsx` (в репозитории может быть пример).

### Оценка цены CatBoost

Подключается автоматически в боте, если найдена модель:

- по умолчанию: `../parser2/avby_price_model.cbm`;
- или задайте `PARSER2_DIR=C:\path\to\parser2`.

Без модели бот всё равно работает; блок CatBoost в карточке будет с ошибкой «нет модели».

---

## Структура проекта (основное)

```
parser_app.py          — Telegram-бот (главная точка входа)
damage_analysis.py     — отчёт по повреждениям, подсветка на фото
damage_llm.py          — запросы GLM vision (боксы ржавчины)
listing_verdict.py     — итоговый вердикт LLM
catboost_insight.py    — NLP-флаги и прогноз цены
kufar_listing.py       — разбор Kufar
parser_console.py      — пакетный парсер av.by
rust_train_studio.py   — GUI: HITL, обучение YOLO, GLM→4K
glm_4k_train_pipeline.py — скриптовый пайплайн разметки/обучения
rust_hitl_core.py      — датасет, константы, sync
scripts/               — вспомогательные CLI
docs/KURSOVAYA_ZAPISKA.md — пояснительная записка (курсовая)
```

Данные и артефакты (не в git): `.cache/`, `parsed_cars/`, `images_4k$/`, `datasets/`, `runs/`, `*.pt`, `.env`.

---

## Типичные проблемы

| Симптом | Что сделать |
|---------|-------------|
| `не задан токен бота` | заполнить `TG_bot_api` в `.env` |
| `уже запущен другой экземпляр` | закрыть второй `parser_app.py` или сменить `TG_LOCK_PORT` |
| `--test-llm` → нет ключа | `llm_api` или `DAMAGE_LLM_API_KEY` в `.env` |
| Долго «Анализирую кузов…» | нормально для GLM; уменьшите `DAMAGE_MAX_PHOTOS` |
| Нет оценки CatBoost | положить модель в `parser2` или отключить ожидание в отчёте |
| `Conflict` в Telegram | два бота с одним токеном |
| Ошибки SSL av.by | в `.env` уже `AVBY_VERIFY_SSL=0`; проверьте сеть |

Логи: запуск с флагом `python parser_app.py --verbose`.

---

## Документация и курсовая

- Пояснительная записка: [docs/KURSOVAYA_ZAPISKA.md](docs/KURSOVAYA_ZAPISKA.md)
- Отчёт по метрикам YOLO: [STEP1_REPORT.md](STEP1_REPORT.md)
- Скриншоты для записки: [docs/screenshots/README.md](docs/screenshots/README.md)

---

## Зависимости

Основной список: [requirements.txt](requirements.txt). GPU-вариант PyTorch: [requirements-gpu.txt](requirements-gpu.txt) (скрипт `scripts/install_torch_cuda.ps1`).

---

## Лицензия и использование

Учебный проект. Ключи API и персональные данные в репозиторий не коммитить. При демонстрации используйте свой токен бота и свой ключ LLM.