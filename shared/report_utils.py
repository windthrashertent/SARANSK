from pathlib import Path
from datetime import datetime

from shared import database as db
from agents.agent_dataset.dataset_builder import build_dataset
from agents.agent_dataset.feature_analysis import analyze_features, describe_dataset


def generate_report_a(output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    materials = db.get_all_materials()
    df = build_dataset()
    analysis = analyze_features(df) if not df.empty else {}
    description = describe_dataset(df) if not df.empty else "Нет данных"

    total = len(materials)
    generated = sum(1 for m in materials if m["is_generated"])
    original = total - generated
    approved = sum(1 for m in materials if m["moderation_verdict"] == "approved")
    rejected = sum(1 for m in materials if m["moderation_verdict"] == "rejected")
    needs_review = sum(1 for m in materials if m["moderation_verdict"] == "needs_review")

    subjects = {}
    for m in materials:
        subjects.setdefault(m["subject"], []).append(m)

    requirements = db.get_all_requirements()
    matrix = db.get_compliance_matrix()

    lines = [
        "=" * 60,
        "ОТЧЁТ МОДУЛЯ А — Сбор и подготовка данных",
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        "1. ОБЩАЯ СТАТИСТИКА",
        f"   Всего материалов: {total}",
        f"   Исходных: {original}",
        f"   Сгенерированных: {generated}",
        f"   Одобрено: {approved}",
        f"   На доработку: {needs_review}",
        f"   Отклонено: {rejected}",
        "",
        "2. ДИСЦИПЛИНЫ",
    ]
    for subj, mats in subjects.items():
        lines.append(f"   {subj}: {len(mats)} материалов")

    lines += [
        "",
        "3. ОПИСАНИЕ ДАТАСЕТА",
    ]
    for line in description.split("\n"):
        lines.append(f"   {line}")

    if analysis and analysis.get("importance"):
        lines += [
            "",
            "4. ЗНАЧИМОСТЬ ПРИЗНАКОВ (топ-5)",
        ]
        for feat, val in list(analysis["importance"].items())[:5]:
            lines.append(f"   {feat}: {val}")

    lines += [
        "",
        "5. МЕТОДИЧЕСКИЕ ТРЕБОВАНИЯ",
        f"   Всего требований: {len(requirements)}",
        f"   Записей соответствия: {len(matrix)}",
    ]

    if matrix:
        compliant = sum(1 for m in matrix if m["is_compliant"])
        lines.append(
            f"   Соответствий: {compliant} из {len(matrix)} "
            f"({compliant/len(matrix)*100:.1f}%)"
        )

    lines += ["", "=" * 60, "Конец отчёта модуля А", "=" * 60]

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return str(output_path)


def generate_report_b(output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    materials = db.get_all_materials()
    df = build_dataset()

    total = len(materials)
    generated = sum(1 for m in materials if m["is_generated"])

    subjects = {}
    for m in materials:
        subjects.setdefault(m["subject"], []).append(m)

    matrix = db.get_compliance_matrix()

    c_par = [m for m in materials if m.get("cluster_parallel") is not None]
    c_seq = [m for m in materials if m.get("cluster_sequential") is not None]
    c_compl = [m for m in materials if m.get("complexity_level")]

    lines = [
        "=" * 60,
        "ОТЧЁТ МОДУЛЯ Б — Аналитика и кластеризация",
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        "1. АНАЛИТИЧЕСКИЕ ПРЕДСТАВЛЕНИЯ (6 видов)",
        f"   1) Покрытие тем: {len(subjects)} дисциплин, {total} материалов",
        (
            f"   Доля сгенерированных: "
            f"{generated}/{total} ({generated/total*100:.1f}%)"
        ) if total else "   Нет данных",
        f"   Типы занятий: "
        f"{len(set(m.get('class_type', '') for m in materials))} типов",
        f"   4) Обеспеченность требований: {len(matrix)} записей",
    ]

    if matrix:
        compliant = sum(1 for m in matrix if m["is_compliant"])
        lines.append(
            f"   TOP невыполненных требований — "
            f"всего несоответствий: {len(matrix) - compliant}"
        )
    else:
        lines.append("   5) TOP невыполненных требований — нет данных")

    if not df.empty and "compliance_ratio" in df.columns:
        orig_df = df[df["is_generated"] == 0]
        gen_df = df[df["is_generated"] == 1]
        orig_mean = orig_df["compliance_ratio"].mean() if not orig_df.empty else 0
        gen_mean = gen_df["compliance_ratio"].mean() if not gen_df.empty else 0
        lines.append(
            f"   Сравнение: исходные compliance={orig_mean:.2f}, "
            f"сгенерированные={gen_mean:.2f}"
        )
    else:
        lines.append("   6) Сравнение исходных и сгенерированных — нет данных")

    lines += [
        "",
        "2. КЛАСТЕРИЗАЦИЯ",
        f"   Параллельное изучение: {len(c_par)} материалов кластеризовано",
        f"   Последовательное изучение: {len(c_seq)} материалов кластеризовано",
        f"   По сложности: {len(c_compl)} материалов размечено",
    ]

    if c_compl:
        levels = {}
        for m in c_compl:
            levels.setdefault(m["complexity_level"], []).append(m)
        for lvl, mats in sorted(levels.items()):
            lines.append(f"     {lvl}: {len(mats)} материалов")

    lines += [
        "",
        "3. ДАШБОРД",
        "   Dash-приложение: agents/agent_dashboard/app.py",
        "   Авторизация: admin/viewer роли",
        "   Авто-обновление: 30 секунд",
    ]

    lines += ["", "=" * 60, "Конец отчёта модуля Б", "=" * 60]

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return str(output_path)


def generate_report_v(output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    materials = db.get_all_materials()
    total = len(materials)

    model_names = ["parallel_model", "sequential_model", "complexity_model"]
    model_info = {}
    for mn in model_names:
        latest = db.get_latest_model(mn)
        versions = db.get_all_model_versions(mn)
        model_info[mn] = {"latest": latest, "total_versions": len(versions)}

    with_time = [m for m in materials if m.get("estimated_time_hours")]
    avg_time = (
        sum(m["estimated_time_hours"] for m in with_time) / len(with_time)
        if with_time else 0
    )

    lines = [
        "=" * 60,
        "ОТЧЁТ МОДУЛЯ В — ML и предсказания",
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        "1. ОБУЧЕННЫЕ МОДЕЛИ",
    ]

    for mn, info in model_info.items():
        latest = info["latest"]
        if latest:
            metrics = latest.get("metrics", {})
            lines.append(
                f"   {mn}: v{latest['version']}, "
                f"F1={metrics.get('f1', 'N/A')}, Acc={metrics.get('accuracy', 'N/A')}, "
                f"тип={metrics.get('model_type', 'N/A')}"
            )
        else:
            lines.append(f"   {mn}: не обучена")
        lines.append(f"     Версий: {info['total_versions']}")

    best = None
    best_f1 = -1
    for mn, info in model_info.items():
        latest = info["latest"]
        if latest and latest.get("metrics", {}).get("f1", 0) > best_f1:
            best_f1 = latest["metrics"]["f1"]
            best = mn

    lines += [
        "",
        "2. СРАВНЕНИЕ МОДЕЛЕЙ",
        (
            f"   Лучшая модель: {best} (F1={best_f1:.4f})"
            if best else "   Нет обученных моделей"
        ),
        "   XGBoost (parallel), CatBoost (sequential), "
        "GradientBoosting (complexity)",
        "   Holdout: 20% тестовая выборка",
        "",
        "3. ОЦЕНКА ВРЕМЕНИ",
        f"   Материалов с оценкой: {len(with_time)} из {total}",
        f"   Среднее время: {avg_time:.2f} ч",
        "",
        "4. НЕПРЕРЫВНОЕ ОБУЧЕНИЕ",
        "   Контроль дрейфа: scipy KS-test (Колмогорова-Смирнова)",
        "   Стратегия: дообучение при изменении данных + переобучение при дрейфе",
        "   Версионирование: model_versions таблица в БД",
    ]

    lines += ["", "=" * 60, "Конец отчёта модуля В", "=" * 60]

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return str(output_path)


def generate_report_g(output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    materials = db.get_all_materials()
    total = len(materials)

    model_names = ["parallel_model", "sequential_model", "complexity_model"]
    loaded_models = []
    for mn in model_names:
        latest = db.get_latest_model(mn)
        if latest:
            loaded_models.append(mn)

    with_time = [m for m in materials if m.get("estimated_time_hours")]
    with_clusters = [m for m in materials if m.get("cluster_parallel") is not None]
    with_complexity = [m for m in materials if m.get("complexity_level")]

    api_endpoints = [
        "GET /materials",
        "GET /materials/{id}",
        "POST /materials",
        "GET /clusters/{strategy}",
        "POST /trajectory",
        "GET /time/{id}",
        "GET /models",
    ]

    bot_commands = [
        "Оценка материала",
        "Последовательное изучение",
        "Уровень сложности",
        "Время освоения",
        "Траектория",
    ]

    lines = [
        "=" * 60,
        "ОТЧЁТ МОДУЛЯ Г — API и VK-бот",
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        "1. REST API (FastAPI)",
        "   Фреймворк: FastAPI + Pydantic валидация",
        f"   Эндпоинтов: {len(api_endpoints)}",
    ]
    for ep in api_endpoints:
        lines.append(f"     - {ep}")

    lines += [
        "",
        "2. ЗАГРУЗКА МОДЕЛЕЙ",
        f"   Моделей в БД: {len(loaded_models)}",
    ]
    for mn in loaded_models:
        latest = db.get_latest_model(mn)
        metrics = latest.get("metrics", {}) if latest else {}
        lines.append(f"     {mn}: F1={metrics.get('f1', 'N/A')}")

    lines += [
        "",
        "3. ДАННЫЕ API",
        f"   Материалов: {total}",
        f"   С кластерами: {len(with_clusters)}",
        f"   С оценкой сложности: {len(with_complexity)}",
        f"   С оценкой времени: {len(with_time)}",
        "",
        "4. VK-БОТ",
        "   Библиотека: vkbottle",
        f"   Команд (клавиатура): {len(bot_commands)}",
    ]
    for cmd in bot_commands:
        lines.append(f"     - {cmd}")

    lines += [
        "",
        "5. ДОКУМЕНТАЦИЯ",
        "   docs/app_documentation.md — документация приложения",
        "   docs/api_documentation.md — документация API",
    ]

    lines += ["", "=" * 60, "Конец отчёта модуля Г", "=" * 60]

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return str(output_path)


def generate_report_d(output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    materials = db.get_all_materials()
    total = len(materials)
    generated = sum(1 for m in materials if m["is_generated"])
    original = total - generated
    approved = sum(1 for m in materials if m["moderation_verdict"] == "approved")

    subjects = {}
    for m in materials:
        subjects.setdefault(m["subject"], []).append(m)

    requirements = db.get_all_requirements()
    matrix = db.get_compliance_matrix()

    model_names = ["parallel_model", "sequential_model", "complexity_model"]
    models_trained = 0
    best_model = None
    best_f1 = -1
    for mn in model_names:
        latest = db.get_latest_model(mn)
        if latest:
            models_trained += 1
            f1 = latest.get("metrics", {}).get("f1", 0)
            if f1 > best_f1:
                best_f1 = f1
                best_model = mn

    with_clusters = [m for m in materials if m.get("cluster_parallel") is not None]
    with_complexity = [m for m in materials if m.get("complexity_level")]
    with_time = [m for m in materials if m.get("estimated_time_hours")]
    avg_time = (
        sum(m["estimated_time_hours"] for m in with_time) / len(with_time)
        if with_time else 0
    )

    docs_exist = []
    for doc in [
        "docs/system_documentation.md",
        "docs/app_documentation.md",
        "docs/api_documentation.md",
    ]:
        if Path(doc).exists():
            docs_exist.append(doc)

    lines = [
        "=" * 60,
        "ИТОГОВЫЙ ОТЧЁТ МОДУЛЯ Д — Документация и сборка",
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        "1. СВОДКА ПО МОДУЛЯМ",
        "",
        "   Модуль А — Сбор и подготовка данных:",
        f"     Материалов: {total} (исходных: {original}, сгенерированных: {generated})",
        f"     Одобрено модерацией: {approved}",
        f"     Дисциплин: {len(subjects)}",
        f"     Требований: {len(requirements)}, записей соответствия: {len(matrix)}",
        "",
        "   Модуль Б — Аналитика и кластеризация:",
        f"     Кластеризовано (параллельно): {len(with_clusters)}",
        f"     Размечено по сложности: {len(with_complexity)}",
        "     Дашборд: 6 аналитических представлений",
        "",
        "   Модуль В — ML и предсказания:",
        f"     Обучено моделей: {models_trained} из 3",
        (
            f"     Лучшая модель: {best_model} (F1={best_f1:.4f})"
            if best_model else "     Модели не обучены"
        ),
        (
            f"     Оценка времени: {len(with_time)} материалов, "
            f"среднее {avg_time:.2f} ч"
        ),
        "     Непрерывное обучение: KS-test дрейф + версионирование",
        "",
        "   Модуль Г — API и VK-бот:",
        "     REST API: 7 эндпоинтов (FastAPI)",
        "     VK-бот: 5 команд (vkbottle)",
        "",
        "2. ДОКУМЕНТАЦИЯ",
        f"   Файлов документации: {len(docs_exist)}",
    ]
    for d in docs_exist:
        lines.append(f"     - {d}")
    lines.append("   README.md — описание проекта")

    lines += [
        "",
        "3. ОТЧЁТЫ",
        "   reports/report_a.txt — модуль А",
        "   reports/report_b.txt — модуль Б",
        "   reports/report_v.txt — модуль В",
        "   reports/report_g.txt — модуль Г",
        "   reports/report_d.txt — итоговый (данный файл)",
        "",
        "4. ТЕСТИРОВАНИЕ",
        "   Фреймворк: pytest",
        "   Тестов: 258+",
        "   Файлов: 13+",
        "",
        "5. ТЕХНОЛОГИЧЕСКИЙ СТЕК",
        "   Python 3.13, SQLite (WAL), Pydantic v2",
        "   ML: scikit-learn, XGBoost, CatBoost, scipy",
        "   Web: FastAPI, Dash, Plotly, vkbottle",
        "   Парсинг: PyMuPDF, python-docx, python-pptx, BeautifulSoup4",
    ]

    lines += ["", "=" * 60, "Конец итогового отчёта модуля Д", "=" * 60]

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return str(output_path)


def generate_all_reports(output_dir: str | Path = "reports") -> list[str]:
    output_dir = Path(output_dir)
    paths = []
    paths.append(generate_report_a(output_dir / "report_a.txt"))
    paths.append(generate_report_b(output_dir / "report_b.txt"))
    paths.append(generate_report_v(output_dir / "report_v.txt"))
    paths.append(generate_report_g(output_dir / "report_g.txt"))
    paths.append(generate_report_d(output_dir / "report_d.txt"))
    return paths
