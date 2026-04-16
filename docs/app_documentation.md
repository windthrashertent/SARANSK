# Документация приложения

## Архитектура

Система построена на мультиагентной архитектуре. Каждый агент выполняет независимую задачу и взаимодействует с остальными через общую базу данных SQLite и файловую систему...

### Агенты системы

agent_loader | Загрузка и разбор материалов из внешних источников
agent_dataset | Формирование датасета, анализ признаков, визуализации
agent_generator | Генерация недостающих материалов на основе GAP-анализа
agent_dashboard | Веб-дашборд Dash с авторизацией и 6 видами аналитики
agent_clusterer | Кластеризация материалов (параллельная, последовательная, по сложности)
agent_trainer | Обучение ML-моделей (XGBoost, CatBoost, GradientBoosting)
agent_continuous | Непрерывное обучение с контролем дрейфа данных (scipy KS-test)
agent_predictor | Оценка времени освоения и построение траекторий 
agent_api | REST API на FastAPI с Pydantic-валидацией
agent_vkbot | VK-бот с клавиатурой и 5 командами

### Общие модули (shared/)

- **config.py** - загрузка YAML конфигурации, dataclass AppConfig
- **database.py** - SQLite ORM: 5 таблиц, CRUD-операции, WAL-режим
- **models.py** - 11 Pydantic-схем для валидации данных
- **llm_provider.py** - ABC провайдер + RuleBasedProvider (суммаризация, модерация, генерация)
- **report_utils.py** - генерация отчётов модулей А, Б, В, Г

## Структура базы данных

### Таблицы

1. **materials** — учебные материалы (30+ полей включая кластеры, сложность, время)
2. **methodological_requirements** — методические требования (категория, текст)
3. **material_compliance** — матрица соответствия материалов требованиям
4. **model_versions** — версии обученных моделей с метриками
5. **users** — пользователи дашборда (логин, хеш пароля, роль)

## Конфигурация

Файл `config.yaml` в корне проекта:

```yaml
database:
  path: data/db.sqlite
data:
  raw_dir: data/raw
  dataset_path: data/dataset.csv
  models_dir: data/models
vk:
  token: ""
  group_id: 0
api:
  host: 127.0.0.1
  port: 8000
dashboard:
  host: 127.0.0.1
  port: 8050
llm:
  provider: rule_based
```

## Запуск компонентов

### API сервер
```bash
python -m agents.agent_api.main
```

### Дашборд
```bash
python -m agents.agent_dashboard.main
```

### VK-бот
```bash
python -m agents.agent_vkbot.main
```

## ML-модели

### Обученные модели

| Модель | Алгоритм | Задача |
|---|---|---|
| parallel_model | XGBClassifier | Кластеризация для параллельного изучения |
| sequential_model | CatBoostClassifier | Кластеризация для последовательного изучения |
| complexity_model | GradientBoostingClassifier | Определение уровня сложности |

### Признаки моделей

text_length, word_count, annotation_length, media_count, is_generated, has_previous, has_next, compliance_ratio, compliant_count, total_requirements

### Непрерывное обучение

Контроль дрейфа данных реализован через двухвыборочный тест Колмогорова-Смирнова (scipy). При обнаружении дрейфа в >50% признаков запускается переобучение. Версионирование моделей хранится в таблице model_versions.

## Зависимости

Полный список в `requirements.txt`. Основные:
- FastAPI + Uvicorn (REST API)
- Dash + Plotly (дашборд)
- scikit-learn, XGBoost, CatBoost (ML)
- vkbottle (VK-бот)
- pandas, numpy, scipy (обработка данных)
- PyMuPDF, python-docx, python-pptx, BeautifulSoup4 (парсинг документов)
