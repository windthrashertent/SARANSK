import time

from shared.config import get_config
from shared import database as db


def step(n, title):
    print(f"\n{'='*60}")
    print(f"  ШАГ {n}: {title}")
    print(f"{'='*60}")


def main():
    t0 = time.time()

    cfg = get_config()
    db.init_db(cfg.database.abs_path)

    step(1, "Инициализация БД и бла бла бла")
    from agents.agent_loader.moderator import init_default_requirements
    init_default_requirements()
    reqs = db.get_all_requirements()
    print(f"  Требований в БД: {len(reqs)}")

    step(2, "Загрузка материалов из data/raw")
    raw_dir = cfg.data.abs_raw_dir
    if raw_dir.exists() and any(raw_dir.iterdir()):
        from agents.agent_loader.pipeline import process_local_dir
        results = process_local_dir(str(raw_dir))
        ok = sum(1 for r in results if r.get("status") == "ok")
        err = sum(1 for r in results if r.get("status") == "error")
        print(f"  Обработано: {ok} файлов, ошибок: {err}")
    else:
        print("  Каталог data/raw пуст создаем материалы напрямую")
        subjects = ["Математика", "Информатика", "Физика"]
        for i, subj in enumerate(subjects):
            for j in range(3):
                text = f"Учебный материал по дисциплине {subj}. Тема {j+1}. " * 50
                mid = db.insert_material(
                    subject=subj,
                    topic=f"Тема {j+1}",
                    text_content=text,
                    annotation=f"Аннотация к теме {j+1} дисциплины {subj}",
                    source_url="",
                    file_type="txt",
                    media_descriptions="[]",
                    class_type=["лекция", "практика", "лабораторная"][j % 3],
                    is_generated=False,
                )
                from agents.agent_loader.moderator import moderate_material
                moderate_material(mid)
        print(f"  Создано {len(subjects)*3} демо-материалов")

    materials = db.get_all_materials()
    print(f"  Всего материалов в БД: {len(materials)}")

    step(3, "Генерация материалов по пробелам")
    from agents.agent_generator.gap_analysis import gap_analysis
    from agents.agent_generator.generator import generate_materials
    gaps = gap_analysis()
    print(f"  Найдено пробелов: {len(gaps)}")
    if gaps:
        generated = generate_materials(gaps[:3])
        print(f"  Сгенерировано: {len(generated)} материалов")

    step(4, "Формирование датасета и связывание")
    from agents.agent_dataset.linker import link_sequential_materials
    from agents.agent_dataset.dataset_builder import build_dataset, save_dataset
    from agents.agent_dataset.feature_analysis import analyze_features, describe_dataset

    linked = link_sequential_materials()
    print(f"  Связано материалов: {linked}")

    df = build_dataset()
    print(f"  Датасет: {df.shape[0]} строк, {df.shape[1]} столбцов")

    if not df.empty:
        csv_path = save_dataset(df, str(cfg.data.abs_dataset_path))
        print(f"  Сохранён: {csv_path}")

        analysis = analyze_features(df)
        desc = describe_dataset(df)
        print(f"  Описание: {desc[:100]}...")
        if analysis.get("importance"):
            top3 = list(analysis["importance"].items())[:3]
            print(f"  Топ-3 признака: {top3}")

    step(5, "Кластеризация")
    if not df.empty and len(df) >= 3:
        from agents.agent_clusterer.clustering import run_all_clustering
        cl_result = run_all_clustering()
        print(f"  Статус: {cl_result['status']}")
        for key in ["parallel", "sequential", "complexity"]:
            r = cl_result.get(key, {})
            if isinstance(r, dict):
                print(f"    {key}: {r.get('n_clusters', '?')} кластеров")
    else:
        print("  Недостаточно данных для кластеризации")

    step(6, "Обучение ML-моделей")
    materials = db.get_all_materials()
    clustered = [m for m in materials if m.get("cluster_parallel") is not None]
    if len(clustered) >= 5:
        from agents.agent_trainer.trainer import train_all
        train_result = train_all()
        print(f"  {train_result['justification']}")
        for name, metrics in train_result.get("models", {}).items():
            print(f"    {name}: {metrics}")
    else:
        print(f"  Недостаточно кластеризованных материалов ({len(clustered)})")

    step(7, "Непрерывное обучение — проверка дрейфа")
    from agents.agent_continuous.continuous import check_and_retrain
    cont_result = check_and_retrain()
    print(f"  Результат: {cont_result}")

    step(8, "Предсказания и траектории")
    from agents.agent_predictor.predictor import estimate_all_times, build_trajectory
    from shared.models import TrajectoryRequest
    est = estimate_all_times()
    print(f"  Оценено материалов: {len(est)}")

    materials = db.get_all_materials()
    subjects_in_db = list(set(m["subject"] for m in materials))
    if subjects_in_db:
        req = TrajectoryRequest(
            subject=subjects_in_db[0],
            available_hours=10.0,
            preferred_complexity="medium",
        )
        traj = build_trajectory(req)
        print(
            f"  Траектория для '{subjects_in_db[0]}': "
            f"{len(traj.materials)} материалов, "
            f"{traj.total_hours:.2f} ч"
        )

    step(9, "Генерация 5 отчётов")
    from shared.report_utils import generate_all_reports
    paths = generate_all_reports("reports")
    for p in paths:
        print(f"  {p}")

    step(10, "Итоги демонстрации")
    materials = db.get_all_materials()
    total = len(materials)
    generated = sum(1 for m in materials if m["is_generated"])
    models_count = 0
    for mn in ["parallel_model", "sequential_model", "complexity_model"]:
        if db.get_latest_model(mn):
            models_count += 1
    elapsed = time.time() - t0

    print(
        f"  Материалов: {total}"
        f" (исходных: {total-generated},"
        f" сгенерированных: {generated})"
    )
    print(f"  Моделей обучено: {models_count}/3")
    print(f"  Отчётов: {len(paths)}")
    print(f"  Время выполнения: {elapsed:.1f} сек")
    print()
    print(
        "  Для запуска API(доку читай, там пути указаны):     "
        "  python -m agents.agent_api.main"
    )
    print(
        "  Для запуска дашборда(admin | admin, viewer | viewer):"
        "  python -m agents.agent_dashboard.main"
    )
    print(
        "  Для запуска VK-бота(напиши ему начать):  "
        "  python -m agents.agent_vkbot.main"
    )
    print()


if __name__ == "__main__":
    main()
