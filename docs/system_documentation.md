# Комплексная документация системы

## 1. Общее описание

Система «Машинное обучение и большие данные» — мультиагентная платформа для автоматизированного сбора, анализа, классификации и предоставления учебных материалов по дисциплинам высшего образования. Реализует полный цикл: загрузка → модерация → датасет → кластеризация → ML-модели → предсказания → API → VK-бот.

**Технологический стек:**
- Python 3.13, SQLite (WAL-режим), Pydantic v2
- ML: scikit-learn, XGBoost, CatBoost, scipy
- Web: FastAPI, Dash (Plotly), vkbottle
- Парсинг: PyMuPDF, python-docx, python-pptx, BeautifulSoup4
- Тестирование: pytest (258 тестов)

## 2. Архитектура системы

### 2.1 Принцип мультиагентности

Система состоит из 10 автономных агентов, каждый отвечает за свою область. Агенты взаимодействуют через:
- **SQLite** — единое хранилище данных (5 таблиц)
- **Файловую систему** — модели (.pkl), датасет (.csv), визуализации (.png)
- **Импорт модулей** — прямые вызовы между агентами (например, predictor вызывает dataset_builder)

### 2.2 Схема взаимодействия агентов

```
[Внешние источники] → agent_loader → SQLite ← agent_dataset
                                         ↑         ↓
                                    agent_generator  agent_clusterer → agent_trainer
                                                                          ↓
                                                                    agent_continuous
                                                                          ↓
                          agent_api ← agent_predictor ← SQLite + models/
                          agent_vkbot ←─────────────────┘
                          agent_dashboard ← SQLite
```

### 2.3 Общие модули (shared/)

| Модуль | Назначение |
|---|---|
| config.py | Загрузка YAML-конфигурации, dataclass AppConfig с 6 подконфигами |
| database.py | SQLite ORM: 5 таблиц, CRUD/UPSERT, WAL-режим, foreign keys |
| models.py | 11 Pydantic-схем для валидации данных между агентами |
| llm_provider.py | ABC LLMProvider + RuleBasedProvider (суммаризация, модерация, генерация) |
| report_utils.py | Генерация 4 отчётов (А, Б, В, Г) + итоговый |

## 3. Описание агентов

### 3.1 agent_loader — Загрузка и модерация материалов

**Модуль А**, критерии C8–C16.

Файлы:
- `downloader.py` — скачивание файлов по URL (стриминг, лимит 50MB, хеш-имена, 6 расширений)
- `parser.py` — парсинг docx, pdf, pptx, html, txt → текст + описания медиа
- `record_builder.py` — формирование аналитической записи (subject, topic, annotation через LLM)
- `moderator.py` — многокритериальная модерация по 10 требованиям в 3 категориях (structure, content, academic). Пороги: approved ≥70%, needs_review ≥40%, rejected <40%
- `pipeline.py` — конвейер: download → parse → build_record → moderate → save to DB

**Потоки данных:** URL/файл → parser → record_builder → moderator → database

### 3.2 agent_dataset — Формирование датасета

**Модуль А**, критерии C16–C23.

Файлы:
- `dataset_builder.py` — построение DataFrame из БД с вычисляемыми столбцами (text_length, word_count, annotation_length, media_count, compliance_ratio и др.)
- `feature_analysis.py` — анализ значимости признаков (дисперсионный), описание датасета
- `linker.py` — связывание материалов в последовательности (prev/next) по дисциплинам
- `visualizations.py` — 4 типа графиков (модерация, дисциплины, длина текста, значимость)

### 3.3 agent_generator — Генерация материалов

**Модуль А**, критерии C25–C27.

Файлы:
- `gap_analysis.py` — поиск требований с покрытием <50% по дисциплинам
- `generator.py` — генерация текстов (academic/practical), модерация, сохранение в БД с флагом is_generated=True

### 3.4 agent_dashboard — Веб-дашборд

**Модуль Б**, критерии C38–C48.

Файлы:
- `app.py` — Dash-приложение с авторизацией (SHA256 хеш паролей), 2 роли (admin/viewer), 6 аналитических вкладок, автообновление 30 сек (dcc.Interval)

6 видов аналитики:
1. Покрытие тем по дисциплинам
2. Доля сгенерированных материалов
3. Типы занятий
4. Обеспеченность методических требований
5. TOP невыполненных требований
6. Сравнение исходных и сгенерированных

### 3.5 agent_clusterer — Кластеризация

**Модуль Б**, критерии C50–C56.

Файлы:
- `clustering.py` — 3 стратегии кластеризации:
  - **Параллельное изучение**: KMeans на TF-IDF + числовые признаки
  - **Последовательное изучение**: AgglomerativeClustering
  - **По сложности**: KMeans → 3 уровня (начальный/средний/продвинутый)
- Метрики: Silhouette Score, Calinski-Harabasz Index
- Визуализация: t-SNE проекция кластеров
- Автоматическая адаптация n_clusters к количеству данных

### 3.6 agent_trainer — Обучение ML-моделей

**Модуль В**, критерии C67–C70.

Файлы:
- `trainer.py` — обучение 3 моделей:
  - `parallel_model`: XGBClassifier
  - `sequential_model`: CatBoostClassifier
  - `complexity_model`: GradientBoostingClassifier
- 10 признаков: text_length, word_count, annotation_length, media_count, is_generated, has_previous, has_next, compliance_ratio, compliant_count, total_requirements
- Holdout 20%, stratified split
- Метрики: Accuracy, F1, Precision, Recall
- Версионирование моделей + data_hash для отслеживания изменений

### 3.7 agent_continuous — Непрерывное обучение

**Модуль В**, критерии C72–C75.

Файлы:
- `continuous.py` — контроль дрейфа данных через двухвыборочный тест Колмогорова-Смирнова (scipy.stats.ks_2samp). Порог p < 0.05. Дрейф считается обнаруженным при >50% дрейфовых признаков. Стратегии: дообучение при новых данных, полное переобучение при дрейфе.

### 3.8 agent_predictor — Предсказания и траектории

**Модуль В**, критерии C77–C81.

Файлы:
- `predictor.py`:
  - Оценка времени: word_count/200 wpm + media_bonus + complexity_multiplier (0.7–1.5)
  - Построение траектории: фильтрация по дисциплине и сложности, сортировка от простого к сложному, учёт available_hours
  - Визуализация: гистограмма времени, barh по дисциплинам, barh траектории

### 3.9 agent_api — REST API

**Модуль Г**, критерии C92–C94.

Файлы:
- `app.py` — FastAPI с lifespan (загрузка моделей при старте), 7 эндпоинтов:
  - GET /materials — список материалов
  - GET /materials/{id} — материал по ID
  - POST /materials — создание (Pydantic-валидация)
  - GET /clusters/{strategy} — по кластерам
  - POST /trajectory — построение траектории
  - GET /time/{id} — оценка времени
  - GET /models — загруженные модели
- Автодокументация: /docs (Swagger), /redoc (ReDoc)

### 3.10 agent_vkbot — VK-бот

**Модуль Г**, критерии C96–C101.

Файлы:
- `bot.py` — VK Community Bot на vkbottle с клавиатурой и 5 командами:
  - Оценка материала — compliance-анализ
  - Последовательное изучение — материалы по кластерам
  - Уровень сложности — начальный/средний/продвинутый
  - Время освоения — статистика и топ-5
  - Траектория — построение и вывод

## 4. База данных

### 4.1 Схема таблиц

**materials** (30+ полей):
- id, subject, topic, text_content, annotation, moderation_verdict
- source_url, file_type, media_descriptions (JSON), class_type
- is_generated (bool), has_previous (bool), has_next (bool)
- previous_material_id (FK), next_material_id (FK)
- cluster_parallel (int), cluster_sequential (int), complexity_level (text)
- estimated_time_hours (real), created_at, updated_at

**methodological_requirements**: id, category, requirement_text

**material_compliance**: id, material_id (FK), requirement_id (FK), is_compliant (bool), details

**model_versions**: id, model_name, version, file_path, metrics (JSON), data_hash, created_at

**users**: id, username, password_hash, role

### 4.2 Режимы БД
- WAL (Write-Ahead Logging) для конкурентного доступа
- Foreign keys включены
- Context manager для автоматического коммита/отката

## 5. ML-пайплайн

### 5.1 Подготовка данных
1. Загрузка материалов из БД → DataFrame
2. Вычисление признаков (text_length, word_count, compliance_ratio и др.)
3. Кластеризация (3 стратегии) → метки записываются в БД
4. LabelEncoder для целевых переменных
5. Stratified train/test split (80/20)

### 5.2 Обучение
- 3 модели обучаются параллельно
- Каждая модель сохраняется в .pkl с LabelEncoder
- Метрики и data_hash записываются в model_versions

### 5.3 Непрерывное обучение
- При поступлении новых данных: проверка data_hash
- При дрейфе (KS-test, >50% признаков): полное переобучение
- Инкремент версии модели при каждом переобучении

## 6. Конфигурация

Файл `config.yaml`:
```yaml
database:
  path: data/db.sqlite
data:
  raw_dir: data/raw
  dataset_path: data/dataset.csv
  models_dir: data/models
vk:
  token: "<VK API token>"
  group_id: <group_id>
api:
  host: 127.0.0.1
  port: 8000
dashboard:
  host: 127.0.0.1
  port: 8050
llm:
  provider: rule_based
```

## 7. Тестирование

- **258 тестов** в 13 файлах
- Покрытие: все модули shared/, все 10 агентов
- Паттерн: `_fresh_db()` — изолированная SQLite для каждого теста
- Edge-cases: пустые данные, граничные значения, некорректный ввод
- Время выполнения: ~80 секунд

## 8. Развёртывание

### Установка
```bash
pip install -r requirements.txt
```

### Запуск компонентов
```bash
python -m agents.agent_api.main        # REST API (порт 8000)
python -m agents.agent_dashboard.main   # Дашборд (порт 8050)
python -m agents.agent_vkbot.main       # VK-бот
```

### Полный пайплайн
```python
from shared.config import get_config
from shared.database import init_db

cfg = get_config()
init_db(cfg.database.abs_path)

# 1. Загрузка материалов
from agents.agent_loader.pipeline import process_local_dir
process_local_dir("data/raw")

# 2. Формирование датасета
from agents.agent_dataset.dataset_builder import build_dataset
from agents.agent_dataset.linker import link_sequential_materials
link_sequential_materials()
df = build_dataset()

# 3. Кластеризация
from agents.agent_clusterer.clustering import run_all_clustering
run_all_clustering(df)

# 4. Обучение моделей
from agents.agent_trainer.trainer import train_all
train_all()

# 5. Оценка времени
from agents.agent_predictor.predictor import estimate_all_times
estimate_all_times()

# 6. Генерация отчётов
from shared.report_utils import generate_report_a, generate_report_b, generate_report_v, generate_report_g
generate_report_a("reports/report_a.txt")
generate_report_b("reports/report_b.txt")
generate_report_v("reports/report_v.txt")
generate_report_g("reports/report_g.txt")
```
