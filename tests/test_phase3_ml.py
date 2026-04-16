import os
import tempfile

from shared import database as db


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


def _insert_clustered_materials(n=20):
    subjects = ["Математика", "Физика", "Информатика"]
    levels = ["начальный", "средний", "продвинутый"]
    for i in range(n):
        text = f"Материал номер {i}. " * (10 + i * 5)
        mid = db.insert_material(
            subject=subjects[i % 3],
            topic=f"Тема {i}",
            text_content=text,
            class_type="лекция" if i % 2 == 0 else "практика",
        )
        db.update_material(mid,
                           cluster_parallel=i % 3,
                           cluster_sequential=i % 2,
                           complexity_level=levels[i % 3])
        rid = db.insert_requirement("structure", f"Требование {i % 5}")
        db.set_compliance(mid, rid, i % 2 == 0)


class TestTrainer:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def test_train_parallel_not_enough_data(self):
        from agents.agent_trainer.trainer import train_parallel_model
        from agents.agent_dataset.dataset_builder import build_dataset
        db.insert_material("Математика", "Алгебра", "Текст")
        df = build_dataset()
        result = train_parallel_model(df)
        assert result is None

    def test_train_parallel_with_data(self):
        _insert_clustered_materials(20)
        from agents.agent_trainer.trainer import train_parallel_model
        result = train_parallel_model()
        assert result is not None
        assert result["model_name"] == "parallel_model"
        assert result["version"] == 1
        assert "f1" in result["metrics"]
        assert os.path.exists(result["file_path"])
        os.unlink(result["file_path"])

    def test_train_sequential_with_data(self):
        _insert_clustered_materials(20)
        from agents.agent_trainer.trainer import train_sequential_model
        result = train_sequential_model()
        assert result is not None
        assert result["model_name"] == "sequential_model"
        assert "accuracy" in result["metrics"]
        os.unlink(result["file_path"])

    def test_train_complexity_with_data(self):
        _insert_clustered_materials(20)
        from agents.agent_trainer.trainer import train_complexity_model
        result = train_complexity_model()
        assert result is not None
        assert result["model_name"] == "complexity_model"
        os.unlink(result["file_path"])

    def test_compare_models(self):
        _insert_clustered_materials(20)
        from agents.agent_trainer.trainer import compare_models
        result = compare_models()
        assert "models" in result
        assert "best_model" in result
        assert result["best_model"] is not None
        for mn in ["parallel_model", "sequential_model", "complexity_model"]:
            latest = db.get_latest_model(mn)
            if latest and os.path.exists(latest["file_path"]):
                os.unlink(latest["file_path"])

    def test_versioning_increments(self):
        _insert_clustered_materials(20)
        from agents.agent_trainer.trainer import train_parallel_model
        r1 = train_parallel_model()
        r2 = train_parallel_model()
        assert r1["version"] == 1
        assert r2["version"] == 2
        for r in [r1, r2]:
            if os.path.exists(r["file_path"]):
                os.unlink(r["file_path"])


class TestContinuous:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def test_detect_drift_not_enough(self):
        import pandas as pd
        from agents.agent_continuous.continuous import detect_drift
        result = detect_drift(pd.DataFrame(), pd.DataFrame())
        assert result["drift_detected"] is False

    def test_detect_drift_with_data(self):
        import pandas as pd
        import numpy as np
        from agents.agent_continuous.continuous import detect_drift
        np.random.seed(42)
        ref = pd.DataFrame({
            "text_length": np.random.normal(500, 50, 50),
            "word_count": np.random.normal(100, 10, 50),
        })
        cur = pd.DataFrame({
            "text_length": np.random.normal(500, 50, 50),
            "word_count": np.random.normal(100, 10, 50),
        })
        result = detect_drift(ref, cur)
        assert "drift_detected" in result
        assert "drift_share" in result

    def test_retrain_if_needed_no_data(self):
        from agents.agent_continuous.continuous import retrain_if_needed
        result = retrain_if_needed("parallel_model", "cluster_parallel")
        assert result["status"] == "skip"

    def test_retrain_from_scratch(self):
        _insert_clustered_materials(20)
        from agents.agent_continuous.continuous import retrain_from_scratch
        result = retrain_from_scratch("parallel_model", "cluster_parallel")
        assert result["status"] == "retrained"
        assert result["version"] == 1
        if os.path.exists(result["file_path"]):
            os.unlink(result["file_path"])

    def test_model_history(self):
        _insert_clustered_materials(20)
        from agents.agent_continuous.continuous import retrain_from_scratch, get_model_history
        retrain_from_scratch("parallel_model", "cluster_parallel")
        retrain_from_scratch("parallel_model", "cluster_parallel")
        history = get_model_history("parallel_model")
        assert len(history) == 2
        assert history[0]["version"] == 1
        assert history[1]["version"] == 2
        for h in history:
            if os.path.exists(h["file_path"]):
                os.unlink(h["file_path"])


class TestPredictor:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def test_estimate_time_basic(self):
        from agents.agent_predictor.predictor import estimate_time
        mid = db.insert_material("Математика", "Алгебра", "слово " * 200)
        result = estimate_time(mid)
        assert result.material_id == mid
        assert result.estimated_hours > 0
        m = db.get_material(mid)
        assert m["estimated_time_hours"] is not None

    def test_estimate_time_with_complexity(self):
        from agents.agent_predictor.predictor import estimate_time
        mid = db.insert_material("Физика", "Механика", "слово " * 2000)
        db.update_material(mid, complexity_level="продвинутый")
        r1 = estimate_time(mid)
        mid2 = db.insert_material("Физика", "Оптика", "слово " * 2000)
        db.update_material(mid2, complexity_level="начальный")
        r2 = estimate_time(mid2)
        assert r1.estimated_hours > r2.estimated_hours

    def test_estimate_time_nonexistent(self):
        from agents.agent_predictor.predictor import estimate_time
        result = estimate_time(9999)
        assert result.estimated_hours == 0.0

    def test_estimate_all_times(self):
        from agents.agent_predictor.predictor import estimate_all_times
        for i in range(5):
            db.insert_material("Математика", f"Тема {i}", f"Текст {i} " * 50)
        results = estimate_all_times()
        assert len(results) == 5
        assert all(r.estimated_hours > 0 for r in results)

    def test_build_trajectory(self):
        from agents.agent_predictor.predictor import build_trajectory, estimate_time
        from shared.models import TrajectoryRequest
        for i in range(5):
            mid = db.insert_material("Математика", f"Тема {i}", f"Текст {i} " * 100)
            db.update_material(
                mid,
                complexity_level=["начальный", "средний", "продвинутый"][i % 3],
            )
            estimate_time(mid)
        req = TrajectoryRequest(
            subject="Математика",
            available_hours=10,
            preferred_complexity="medium",
        )
        traj = build_trajectory(req)
        assert traj.subject == "Математика"
        assert len(traj.materials) > 0
        assert traj.total_hours > 0

    def test_build_trajectory_empty(self):
        from agents.agent_predictor.predictor import build_trajectory
        from shared.models import TrajectoryRequest
        req = TrajectoryRequest(subject="Несуществующая")
        traj = build_trajectory(req)
        assert len(traj.materials) == 0
        assert traj.total_hours == 0.0

    def test_visualize_time(self):
        from agents.agent_predictor.predictor import estimate_all_times, visualize_time_estimates
        for i in range(5):
            db.insert_material("Математика", f"Тема {i}", "Текст " * 100)
        estimate_all_times()
        out = tempfile.mktemp(suffix=".png")
        try:
            path = visualize_time_estimates(out)
            assert path == out
            assert os.path.exists(out)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_visualize_trajectory(self):
        from agents.agent_predictor.predictor import (
            build_trajectory, visualize_trajectory, estimate_time,
        )
        from shared.models import TrajectoryRequest
        for i in range(3):
            mid = db.insert_material("Физика", f"Тема {i}", "Текст " * 100)
            db.update_material(mid, complexity_level="средний")
            estimate_time(mid)
        req = TrajectoryRequest(subject="Физика")
        traj = build_trajectory(req)
        out = tempfile.mktemp(suffix=".png")
        try:
            path = visualize_trajectory(traj, out)
            assert path == out
            assert os.path.exists(out)
        finally:
            if os.path.exists(out):
                os.unlink(out)


class TestReportV:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def test_report_v_empty(self):
        from shared.report_utils import generate_report_v
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_v(out)
            text = open(path, encoding="utf-8").read()
            assert "МОДУЛЯ В" in text
            assert "ML и предсказания" in text
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_report_v_with_models(self):
        from shared.report_utils import generate_report_v
        _insert_clustered_materials(20)
        from agents.agent_trainer.trainer import train_parallel_model
        r = train_parallel_model()
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_v(out)
            text = open(path, encoding="utf-8").read()
            assert "parallel_model" in text
            assert "v1" in text
        finally:
            if os.path.exists(out):
                os.unlink(out)
            if r and os.path.exists(r["file_path"]):
                os.unlink(r["file_path"])
