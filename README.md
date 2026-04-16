# SARANSK — Машинное обучение и большие данные

Мультиагентная система автоматизированного сбора, анализа, кластеризации и предоставления учебных материалов. Реализует полный ML-пайплайн: загрузка → модерация → датасет → кластеризация → обучение моделей → предсказания → REST API → VK-бот.

## Требования

- Python 3.13+
- Зависимости: см. `requirements.txt`

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Конфигурация

Все параметры задаются в `config.yaml`:
- `database.path` — путь к SQLite-базе
- `data.raw_dir` / `data.models_dir` — каталоги данных
- `vk.token` / `vk.group_id` — параметры VK-бота
- `api.host` / `api.port` — REST API
- `dashboard.host` / `dashboard.port` — веб-дашборд
- `llm.provider` — провайдер LLM (`rule_based`)

## Запуск

```bash
# REST API (порт 8000)
python -m agents.agent_api.main

# Веб-дашборд (порт 8050)
python -m agents.agent_dashboard.main

# VK-бот
python -m agents.agent_vkbot.main
```

## Тестирование

```bash
pytest tests/ -v
```

258 тестов, 13 файлов, ~80 секунд.

## Структура проекта

```
config.yaml                 — конфигурация
requirements.txt            — зависимости
shared/                     — общие модули
  config.py                 — загрузка YAML, AppConfig
  database.py               — SQLite ORM, 5 таблиц
  models.py                 — 11 Pydantic-схем
  llm_provider.py           — LLM-провайдер
  report_utils.py           — генерация 4 отчётов
agents/
  agent_loader/             — загрузка и модерация (docx, pdf, pptx, html, txt)
  agent_dataset/            — формирование датасета, анализ признаков, связывание
  agent_generator/          — генерация материалов по пробелам покрытия
  agent_dashboard/          — Dash-дашборд, авторизация, 6 аналитик
  agent_clusterer/          — 3 стратегии кластеризации, t-SNE
  agent_trainer/            — XGBoost, CatBoost, GradientBoosting
  agent_continuous/         — дрейф (KS-test), автопереобучение
  agent_predictor/          — оценка времени, траектории
  agent_api/                — FastAPI, 7 эндпоинтов
  agent_vkbot/              — VK-бот, 5 команд
tests/                      — pytest-тесты (258)
data/                       — БД, датасет, модели, сырые файлы
reports/                    — текстовые отчёты
docs/                       — документация
```

## Технологии

| Область | Стек |
|---|---|
| ML | scikit-learn, XGBoost, CatBoost, scipy |
| Web | FastAPI, Dash, Plotly |
| Парсинг | PyMuPDF, python-docx, python-pptx, BeautifulSoup4 |
| Бот | vkbottle |
| БД | SQLite (WAL) |
| Валидация | Pydantic v2 |
| Тесты | pytest |

## Документация

- [docs/system_documentation.md](docs/system_documentation.md) — комплексная документация системы
- [docs/app_documentation.md](docs/app_documentation.md) — документация приложения
- [docs/api_documentation.md](docs/api_documentation.md) — документация REST API

## Лицензия

Учебный проект
