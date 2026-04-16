# Документация API

## Запускается вот так

```bash
python -m agents.agent_api.main
```

Автоматическая документация доступна по адресам:
 - Swagger UI: `http://127.0.0.1:8000/docs`
 - ReDoc: `http://127.0.0.1:8000/redoc`

## Эндпоинты

### 1. GET /materials

Получение списка всех материалов...

**Ответ**: `list[MaterialResponse]`

```json
[
  {
    "id": 1,
    "subject": "Математика",
    "topic": "Линейная алгебра",
    "text_content": "...",
    "annotation": "...",
    "moderation_verdict": "approved",
    "source_url": "",
    "file_type": "",
    "media_descriptions": [],
    "class_type": "лекция",
    "is_generated": false,
    "has_previous": false,
    "has_next": true,
    "previous_material_id": null,
    "next_material_id": 2,
    "cluster_parallel": 0,
    "cluster_sequential": 1,
    "complexity_level": "средний",
    "estimated_time_hours": 1.5
  }
]
```

### 2. GET /materials/{material_id}

Получение материала по ID...

**Параметры пути**:
- `material_id` (int) - ID материала

**Ответ**: `MaterialResponse`

**Ошибки**:
- 404 — Material not found

### 3. POST /materials

Создание нового материала с Pydantic...

**Тело запроса**: `MaterialCreate`

```json
{
  "subject": "Физика",
  "topic": "Механика",
  "text_content": "Содержание материала...",
  "annotation": "Краткая аннотация",
  "source_url": "",
  "file_type": "",
  "media_descriptions": [],
  "class_type": "лекция",
  "is_generated": false
}
```

**Ответ**: `MaterialResponse` (status 201)

### 4. GET /clusters/{strategy}

Получение материалов по кластерам...

**Параметры пути**:
- `strategy` (str) - `parallel` или `sequential`

**Query-параметры**:
- `cluster_id` (int, default=0) - номер кластера

**Ответ**: `list[MaterialResponse]`

**Ошибки**:
- 400 - Strategy must be 'parallel' or 'sequential'

### 5. POST /trajectory

Построение индивидуальной траектории обучения...

**Тело запроса**: `TrajectoryRequest`

```json
{
  "subject": "Математика",
  "goal": "",
  "available_hours": 10.0,
  "preferred_complexity": "medium"
}
```

**Ответ**: `TrajectoryResponse`

```json
{
  "subject": "Математика",
  "materials": [...],
  "total_hours": 8.5,
  "description": "Траектория по 'Математика': 5 материалов, ~8.5 ч."
}
```

### 6. GET /time/{material_id}

Оценка времени освоения материала...

**Параметры пути**:
- `material_id` (int) - ID материала

**Ответ**: `TimeEstimation`

```json
{
  "material_id": 1,
  "estimated_hours": 1.5,
  "confidence": 0.8
}
```

**Ошибки**:
- 404 — Material not found

### 7. GET /models

Информация о загруженных ML моделях...

**Ответ**:

```json
{
  "loaded": ["parallel_model", "sequential_model", "complexity_model"],
  "count": 3
}
```

### MaterialResponse

Все поля MaterialCreate + id, moderation_verdict, has_previous, has_next, previous_material_id, next_material_id, cluster_parallel, cluster_sequential, complexity_level, estimated_time_hours.

### TrajectoryRequest


### TrajectoryResponse


### TimeEstimation


## Загрузка моделей

При старте API-сервер автоматически загружает все .pkl файлы из директории data/models/. Модели доступны через эндпоинты кластеризации и оценки времени...
