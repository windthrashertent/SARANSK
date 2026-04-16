import tempfile
import os

import pandas as pd
import numpy as np
import pytest

import shared.database as db
from shared.config import reset_config, get_config
from shared.models import (
    MaterialCreate, TrajectoryRequest, TrajectoryResponse,
    ClusteringResult, UserCreate, UserResponse,
    ModelVersionInfo, ModerationResult, ComplianceResult,
)


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


class TestDatabaseAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_upsert_existing_url(self):
        mid1 = db.upsert_material("http://a.com", subject="A", topic="T", text_content="V1")
        mid2 = db.upsert_material("http://a.com", subject="B", topic="T2", text_content="V2")
        assert mid1 == mid2
        mat = db.get_material(mid1)
        assert mat["subject"] == "B"
        assert mat["text_content"] == "V2"

    def test_multiple_model_versions(self):
        db.insert_model_version("m", 1, "p1.pkl", {"f1": 0.8}, "h1")
        db.insert_model_version("m", 2, "p2.pkl", {"f1": 0.9}, "h2")
        db.insert_model_version("m", 3, "p3.pkl", {"f1": 0.85}, "h3")
        latest = db.get_latest_model("m")
        assert latest["version"] == 3
        all_v = db.get_all_model_versions("m")
        assert len(all_v) == 3

    def test_insert_user_and_get(self):
        db.insert_user("admin", "hashed_pw", "admin")
        user = db.get_user("admin")
        assert user is not None
        assert user["username"] == "admin"
        assert user["role"] == "admin"

    def test_get_user_nonexistent(self):
        assert db.get_user("ghost") is None

    def test_compliance_multiple_reqs(self):
        mid = db.insert_material("S", "T", "C")
        r1 = db.insert_requirement("cat1", "Req 1")
        r2 = db.insert_requirement("cat2", "Req 2")
        r3 = db.insert_requirement("cat3", "Req 3")
        db.set_compliance(mid, r1, True, "ok")
        db.set_compliance(mid, r2, False, "fail")
        db.set_compliance(mid, r3, True, "ok2")
        comps = db.get_compliance_for_material(mid)
        assert len(comps) == 3
        compliant = sum(1 for c in comps if c["is_compliant"])
        assert compliant == 2

    def test_update_material_cluster_fields(self):
        mid = db.insert_material("S", "T", "C")
        db.update_material(
            mid, cluster_parallel=0,
            cluster_sequential=1, complexity_level="средний",
        )
        mat = db.get_material(mid)
        assert mat["cluster_parallel"] == 0
        assert mat["cluster_sequential"] == 1
        assert mat["complexity_level"] == "средний"

    def test_update_material_estimated_time(self):
        mid = db.insert_material("S", "T", "C")
        db.update_material(mid, estimated_time_hours=2.5)
        mat = db.get_material(mid)
        assert mat["estimated_time_hours"] == 2.5

    def test_insert_material_default_values(self):
        mid = db.insert_material("S", "T", "C")
        mat = db.get_material(mid)
        assert mat["annotation"] == ""
        assert mat["source_url"] == ""
        assert mat["file_type"] == ""
        assert mat["media_descriptions"] == []
        assert mat["is_generated"] == 0
        assert mat["has_previous"] == 0
        assert mat["has_next"] == 0

    def test_get_all_requirements_with_data(self):
        db.insert_requirement("cat", "Req A")
        db.insert_requirement("cat", "Req B")
        reqs = db.get_all_requirements()
        assert len(reqs) == 2


class TestLLMProviderAdvanced:

    def setup_method(self):
        from shared.llm_provider import RuleBasedProvider
        self.provider = RuleBasedProvider()

    def test_summarize_long_text(self):
        text = ". ".join([f"Предложение номер {i} о теме" for i in range(50)])
        result = self.provider.summarize(text)
        assert len(result) < len(text)
        assert len(result) > 0

    def test_moderate_all_keywords(self):
        text = "Введение. Цель работы. Методология. Заключение. Список литературы."
        reqs = [
            "наличие введения",
            "наличие целей и задач",
            "описание методологии",
            "наличие заключения",
            "ссылки на литературу",
        ]
        results = self.provider.moderate(text, reqs)
        assert len(results) == 5
        for k, v in results.items():
            assert isinstance(v, bool)

    def test_generate_academic(self):
        text = self.provider.generate("Математика", "Линейная алгебра", "academic")
        assert "Математика" in text
        assert "Линейная алгебра" in text

    def test_generate_practical(self):
        text = self.provider.generate("Физика", "Механика", "practical")
        assert "Физика" in text
        assert "Механика" in text

    def test_create_provider_default(self):
        from shared.llm_provider import create_provider
        p = create_provider("rule_based")
        assert p is not None

    def test_create_provider_unknown(self):
        from shared.llm_provider import create_provider
        with pytest.raises(ValueError):
            create_provider("nonexistent_type")


class TestParserEdgeCases:

    def test_parse_txt_file(self):
        from agents.agent_loader.parser import parse_file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8",
        ) as f:
            f.write("Простой текстовый документ для проверки.")
            tmp = f.name
        try:
            result = parse_file(tmp)
            assert "Простой текстовый" in result["text"]
        finally:
            os.unlink(tmp)

    def test_parse_html_file(self):
        from agents.agent_loader.parser import parse_file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", delete=False, encoding="utf-8",
        ) as f:
            f.write("<html><body><p>Текст HTML</p></body></html>")
            tmp = f.name
        try:
            result = parse_file(tmp)
            assert "Текст HTML" in result["text"]
        finally:
            os.unlink(tmp)

    def test_parse_unsupported_extension(self):
        from agents.agent_loader.parser import parse_file
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"data")
            tmp = f.name
        try:
            with pytest.raises(ValueError):
                parse_file(tmp)
        finally:
            os.unlink(tmp)


class TestModeratorAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_moderate_approved(self):
        from agents.agent_loader.moderator import init_default_requirements, moderate_material
        init_default_requirements()
        text = (
            "Введение. Цель работы — изучить тему. Методология исследования. "
            "Задачи: анализ литературы. Результаты и выводы. Заключение. "
            "Список литературы. Структура документа чёткая."
        )
        mid = db.insert_material("S", "T", text)
        result = moderate_material(mid)
        assert result.overall_verdict in ("approved", "needs_review", "rejected")
        assert result.total_count == 10

    def test_moderate_empty_text(self):
        from agents.agent_loader.moderator import init_default_requirements, moderate_material
        init_default_requirements()
        mid = db.insert_material("S", "T", "")
        result = moderate_material(mid)
        assert result.overall_verdict == "rejected"

    def test_init_default_requirements_idempotent(self):
        from agents.agent_loader.moderator import init_default_requirements
        init_default_requirements()
        count1 = len(db.get_all_requirements())
        init_default_requirements()
        count2 = len(db.get_all_requirements())
        assert count1 == count2


class TestDatasetBuilderAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_build_dataset_computed_columns(self):
        from agents.agent_dataset.dataset_builder import build_dataset
        mid = db.insert_material("Математика", "Алгебра", "слово " * 50, annotation="Аннотация")
        rid = db.insert_requirement("cat", "Req")
        db.set_compliance(mid, rid, True)
        df = build_dataset()
        assert not df.empty
        assert "text_length" in df.columns
        assert "word_count" in df.columns
        assert "annotation_length" in df.columns
        assert "compliance_ratio" in df.columns
        assert df.iloc[0]["word_count"] == 50
        assert df.iloc[0]["compliance_ratio"] == 1.0

    def test_build_dataset_multiple_materials(self):
        from agents.agent_dataset.dataset_builder import build_dataset
        for i in range(5):
            db.insert_material("S", f"T{i}", f"Текст {i} " * 20)
        df = build_dataset()
        assert len(df) == 5


class TestLinkerAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_link_creates_chain(self):
        from agents.agent_dataset.linker import link_sequential_materials, get_chain
        for i in range(4):
            db.insert_material("Математика", f"Тема {i}", f"Текст {i}")
        count = link_sequential_materials()
        assert count == 4
        chain = get_chain(1)
        assert len(chain) == 4

    def test_link_multiple_subjects(self):
        from agents.agent_dataset.linker import link_sequential_materials, get_chain
        db.insert_material("Математика", "T1", "Text1")
        db.insert_material("Математика", "T2", "Text2")
        db.insert_material("Физика", "T3", "Text3")
        db.insert_material("Физика", "T4", "Text4")
        count = link_sequential_materials()
        assert count == 4
        chain_m = get_chain(1)
        assert len(chain_m) == 2
        chain_p = get_chain(3)
        assert len(chain_p) == 2


class TestGapAnalysisAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_find_gaps_all_compliant(self):
        from agents.agent_generator.gap_analysis import gap_analysis
        mid = db.insert_material("S", "T", "text")
        rid = db.insert_requirement("cat", "req")
        db.set_compliance(mid, rid, True)
        gaps = gap_analysis()
        assert len(gaps) == 0

    def test_find_gaps_below_threshold(self):
        from agents.agent_generator.gap_analysis import gap_analysis
        mid1 = db.insert_material("Математика", "T1", "text")
        mid2 = db.insert_material("Математика", "T2", "text")
        rid = db.insert_requirement("cat", "req")
        db.set_compliance(mid1, rid, False)
        db.set_compliance(mid2, rid, False)
        gaps = gap_analysis()
        assert len(gaps) >= 1
        assert gaps[0]["subject"] == "Математика"


class TestTrainerAdvanced:

    def setup_method(self):
        reset_config()
        self.path = _fresh_db()
        from agents.agent_trainer import trainer
        trainer.MODELS_DIR = None

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def _insert_training_data(self, n=20):
        from agents.agent_loader.moderator import init_default_requirements, moderate_material
        from agents.agent_dataset.dataset_builder import build_dataset
        from agents.agent_clusterer.clustering import (
            cluster_parallel, cluster_sequential, cluster_complexity,
        )
        init_default_requirements()
        for i in range(n):
            text = f"Материал {i}. " * (30 + i * 5)
            mid = db.insert_material(
                subject=["Математика", "Физика", "Информатика"][i % 3],
                topic=f"Тема {i}", text_content=text,
            )
            moderate_material(mid)
        ds = build_dataset()
        if not ds.empty and len(ds) >= 3:
            r1 = cluster_parallel(ds)
            for idx, row in ds.iterrows():
                db.update_material(int(row["id"]), cluster_parallel=int(r1.labels[idx]))
            r2 = cluster_sequential(ds)
            for idx, row in ds.iterrows():
                db.update_material(int(row["id"]), cluster_sequential=int(r2.labels[idx]))
            r3 = cluster_complexity(ds)
            for idx, row in ds.iterrows():
                db.update_material(int(row["id"]), complexity_level=r3.labels[idx])
        return build_dataset()

    def test_train_all(self):
        from agents.agent_trainer.trainer import train_all
        self._insert_training_data(25)
        result = train_all()
        assert "models" in result
        assert "best_model" in result

    def test_data_hash_deterministic(self):
        from agents.agent_trainer.trainer import _data_hash
        X = np.array([[1, 2], [3, 4]])
        y = np.array([0, 1])
        h1 = _data_hash(X, y)
        h2 = _data_hash(X, y)
        assert h1 == h2

    def test_data_hash_different(self):
        from agents.agent_trainer.trainer import _data_hash
        X1 = np.array([[1, 2], [3, 4]])
        X2 = np.array([[5, 6], [7, 8]])
        y = np.array([0, 1])
        assert _data_hash(X1, y) != _data_hash(X2, y)

    def test_compute_metrics_binary(self):
        from agents.agent_trainer.trainer import _compute_metrics
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 0])
        m = _compute_metrics(y_true, y_pred)
        assert "accuracy" in m
        assert "f1" in m
        assert "precision" in m
        assert "recall" in m
        assert 0 <= m["accuracy"] <= 1

    def test_compute_metrics_multiclass(self):
        from agents.agent_trainer.trainer import _compute_metrics
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 2, 1])
        m = _compute_metrics(y_true, y_pred)
        assert 0 <= m["f1"] <= 1

    def test_get_next_version_no_model(self):
        from agents.agent_trainer.trainer import _get_next_version
        assert _get_next_version("brand_new_model") == 1

    def test_get_next_version_increment(self):
        from agents.agent_trainer.trainer import _get_next_version
        db.insert_model_version("test_model", 1, "a.pkl", {}, "h")
        db.insert_model_version("test_model", 2, "b.pkl", {}, "h")
        assert _get_next_version("test_model") == 3

    def test_prepare_training_data_too_few(self):
        from agents.agent_trainer.trainer import _prepare_training_data
        df = pd.DataFrame({"target": ["A", "B"], "text_length": [10, 20]})
        result = _prepare_training_data(df, "target")
        assert result[0] is None

    def test_prepare_training_data_empty_target(self):
        from agents.agent_trainer.trainer import _prepare_training_data
        df = pd.DataFrame({"target": ["", "", "", ""], "text_length": [10, 20, 30, 40]})
        result = _prepare_training_data(df, "target")
        assert result[0] is None

    def test_prepare_training_data_missing_col(self):
        from agents.agent_trainer.trainer import _prepare_training_data
        df = pd.DataFrame({"other_col": [1, 2, 3, 4, 5]})
        with pytest.raises(KeyError):
            _prepare_training_data(df, "missing_target")


class TestContinuousAdvanced:

    def setup_method(self):
        reset_config()
        self.path = _fresh_db()
        from agents.agent_trainer import trainer
        trainer.MODELS_DIR = None

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_detect_drift_empty_dataframes(self):
        from agents.agent_continuous.continuous import detect_drift
        result = detect_drift(pd.DataFrame(), pd.DataFrame())
        assert result["drift_detected"] is False

    def test_detect_drift_partial_columns(self):
        from agents.agent_continuous.continuous import detect_drift
        ref = pd.DataFrame({"text_length": [100, 200, 300], "extra_col": [1, 2, 3]})
        cur = pd.DataFrame({"text_length": [100, 200, 300], "extra_col": [4, 5, 6]})
        result = detect_drift(ref, cur)
        assert "drift_share" in result

    def test_get_model_history_empty(self):
        from agents.agent_continuous.continuous import get_model_history
        h = get_model_history("nonexistent")
        assert h == []

    def test_get_model_history_with_data(self):
        from agents.agent_continuous.continuous import get_model_history
        db.insert_model_version("model_x", 1, "a.pkl", {"f1": 0.8}, "h1")
        db.insert_model_version("model_x", 2, "b.pkl", {"f1": 0.9}, "h2")
        h = get_model_history("model_x")
        assert len(h) == 2


class TestPredictorAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_estimate_time_with_media(self):
        from agents.agent_predictor.predictor import estimate_time
        mid = db.insert_material(
            "S", "T", "слово " * 200,
            media_descriptions=["img1", "img2", "img3"],
        )
        r = estimate_time(mid)
        assert r.estimated_hours > 0
        mat = db.get_material(mid)
        assert mat["estimated_time_hours"] > 0

    def test_estimate_time_complexity_beginner(self):
        from agents.agent_predictor.predictor import estimate_time
        mid = db.insert_material("S", "T", "слово " * 200)
        db.update_material(mid, complexity_level="начальный")
        r = estimate_time(mid)
        assert r.estimated_hours > 0

    def test_estimate_time_complexity_advanced(self):
        from agents.agent_predictor.predictor import estimate_time
        mid1 = db.insert_material("S", "T1", "слово " * 5000)
        mid2 = db.insert_material("S", "T2", "слово " * 5000)
        db.update_material(mid1, complexity_level="начальный")
        db.update_material(mid2, complexity_level="продвинутый")
        r1 = estimate_time(mid1)
        r2 = estimate_time(mid2)
        assert r2.estimated_hours > r1.estimated_hours

    def test_estimate_time_nonexistent(self):
        from agents.agent_predictor.predictor import estimate_time
        r = estimate_time(9999)
        assert r.estimated_hours == 0.0
        assert r.confidence == 0.0

    def test_estimate_all_times(self):
        from agents.agent_predictor.predictor import estimate_all_times
        for i in range(3):
            db.insert_material("S", f"T{i}", "слово " * 100)
        results = estimate_all_times()
        assert len(results) == 3

    def test_build_trajectory_sorted_by_complexity(self):
        from agents.agent_predictor.predictor import build_trajectory, estimate_time
        mid1 = db.insert_material("Математика", "Продвинутый", "текст " * 100)
        mid2 = db.insert_material("Математика", "Начальный", "текст " * 100)
        mid3 = db.insert_material("Математика", "Средний", "текст " * 100)
        db.update_material(mid1, complexity_level="продвинутый")
        db.update_material(mid2, complexity_level="начальный")
        db.update_material(mid3, complexity_level="средний")
        for mid in [mid1, mid2, mid3]:
            estimate_time(mid)
        req = TrajectoryRequest(subject="Математика")
        traj = build_trajectory(req)
        levels = [m.complexity_level for m in traj.materials]
        order = {"начальный": 0, "средний": 1, "продвинутый": 2}
        numeric = [order.get(lv, 1) for lv in levels]
        assert numeric == sorted(numeric)


class TestAPIAdvanced:

    def setup_method(self):
        reset_config()
        self.db_path = _fresh_db()
        from agents.agent_api.app import app, _models
        _models.clear()
        from fastapi.testclient import TestClient
        self.client = TestClient(app)

    def test_create_and_list(self):
        body = {"subject": "A", "topic": "T", "text_content": "Текст"}
        r = self.client.post("/materials", json=body)
        assert r.status_code == 201
        r2 = self.client.get("/materials")
        assert any(m["subject"] == "A" for m in r2.json())

    def test_create_material_is_generated_flag(self):
        body = {"subject": "A", "topic": "T", "text_content": "X", "is_generated": True}
        r = self.client.post("/materials", json=body)
        assert r.status_code == 201
        assert r.json()["is_generated"] is True

    def test_clusters_sequential(self):
        mid = db.insert_material("A", "T", "X")
        db.update_material(mid, cluster_sequential=2)
        r = self.client.get("/clusters/sequential?cluster_id=2")
        assert r.status_code == 200
        assert len(r.json()) == 1

    def test_clusters_parallel_empty(self):
        r = self.client.get("/clusters/parallel?cluster_id=99")
        assert r.status_code == 200
        assert r.json() == []

    def test_trajectory_with_hours(self):
        for i in range(5):
            mid = db.insert_material("Физика", f"Тема {i}", "слово " * 300)
            db.update_material(mid, complexity_level="средний", estimated_time_hours=0.5)
        body = {"subject": "Физика", "available_hours": 1.0, "preferred_complexity": "medium"}
        r = self.client.post("/trajectory", json=body)
        assert r.status_code == 200
        data = r.json()
        assert data["total_hours"] <= 1.0 * 1.2 + 0.5

    def test_time_stores_in_db(self):
        mid = db.insert_material("A", "T", "слово " * 500)
        r = self.client.get(f"/time/{mid}")
        assert r.status_code == 200
        mat = db.get_material(mid)
        assert mat["estimated_time_hours"] > 0

    def test_models_empty(self):
        r = self.client.get("/models")
        assert r.json()["count"] == 0
        assert r.json()["loaded"] == []


class TestVKBotAdvanced:

    def setup_method(self):
        reset_config()
        _fresh_db()

    def test_keyboard_button_count(self):
        from agents.agent_vkbot.bot import _main_keyboard
        import json as json_mod
        kb = json_mod.loads(_main_keyboard())
        total_buttons = sum(len(row) for row in kb["buttons"])
        assert total_buttons == 5

    def test_format_without_optional_fields(self):
        from agents.agent_vkbot.bot import _format_material_short
        m = {"id": 1, "subject": "X", "topic": "Y", "moderation_verdict": "pending"}
        text = _format_material_short(m)
        assert "ID: 1" in text
        assert "pending" in text
        assert "Сложность" not in text
        assert "Время" not in text

    def test_format_with_all_fields(self):
        from agents.agent_vkbot.bot import _format_material_short
        m = {
            "id": 5, "subject": "Информатика", "topic": "Алгоритмы",
            "class_type": "практика", "moderation_verdict": "approved",
            "complexity_level": "продвинутый", "estimated_time_hours": 3.0,
        }
        text = _format_material_short(m)
        assert "Информатика" in text
        assert "продвинутый" in text
        assert "3.0" in text


class TestReportsAdvanced:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_report_a_empty_db(self):
        from shared.report_utils import generate_report_a
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_a(out)
        text = open(path, encoding="utf-8").read()
        assert "ОТЧЁТ МОДУЛЯ А" in text
        assert "Всего материалов: 0" in text

    def test_report_b_empty_db(self):
        from shared.report_utils import generate_report_b
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_b(out)
        text = open(path, encoding="utf-8").read()
        assert "МОДУЛЯ Б" in text

    def test_report_v_empty_db(self):
        from shared.report_utils import generate_report_v
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_v(out)
        text = open(path, encoding="utf-8").read()
        assert "МОДУЛЯ В" in text
        assert "KS-test" in text

    def test_report_g_empty_db(self):
        from shared.report_utils import generate_report_g
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_g(out)
        text = open(path, encoding="utf-8").read()
        assert "ОТЧЁТ МОДУЛЯ Г" in text
        assert "Материалов: 0" in text

    def test_report_a_with_generated_and_moderated(self):
        from agents.agent_loader.moderator import init_default_requirements, moderate_material
        from shared.report_utils import generate_report_a
        init_default_requirements()
        mid1 = db.insert_material("Математика", "Т1", "Текст один " * 30)
        mid2 = db.insert_material("Физика", "Т2", "Текст два " * 30, is_generated=True)
        moderate_material(mid1)
        moderate_material(mid2)
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_a(out)
        text = open(path, encoding="utf-8").read()
        assert "Всего материалов: 2" in text

    def test_report_g_model_info(self):
        from shared.report_utils import generate_report_g
        db.insert_model_version("parallel_model", 1, "p.pkl", {"f1": 0.95, "accuracy": 0.9}, "h1")
        db.insert_model_version("sequential_model", 1, "s.pkl", {"f1": 0.88}, "h2")
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_g(out)
        text = open(path, encoding="utf-8").read()
        assert "parallel_model" in text
        assert "sequential_model" in text


class TestModelsValidation:

    def test_material_create_with_all_fields(self):
        m = MaterialCreate(
            subject="S", topic="T", text_content="C",
            annotation="A", source_url="http://x.com",
            file_type="pdf", media_descriptions=["a", "b"],
            class_type="лекция", is_generated=True,
        )
        assert m.is_generated is True
        assert len(m.media_descriptions) == 2

    def test_clustering_result_fields(self):
        r = ClusteringResult(strategy="parallel", n_clusters=3, labels=[0, 1, 2])
        assert r.silhouette == 0.0
        assert r.n_clusters == 3

    def test_trajectory_response_fields(self):
        r = TrajectoryResponse(subject="S", materials=[], total_hours=0.0)
        assert r.description == ""

    def test_model_version_info(self):
        m = ModelVersionInfo(model_name="m", version=1, file_path="p.pkl", metrics={"f1": 0.9})
        assert m.data_hash == ""

    def test_moderation_result(self):
        m = ModerationResult(
            material_id=1, overall_verdict="approved",
            compliant_count=2, total_count=3,
        )
        assert m.overall_verdict == "approved"
        assert m.compliant_count == 2

    def test_compliance_result(self):
        c = ComplianceResult(
            material_id=1, requirement_id=1,
            is_compliant=True, details="ok",
        )
        assert c.is_compliant is True

    def test_user_create_defaults(self):
        u = UserCreate(username="u", password="p")
        assert u.role == "viewer"

    def test_user_response(self):
        u = UserResponse(id=1, username="admin", role="admin")
        assert u.username == "admin"


class TestConfigAdvanced:

    def test_config_singleton(self):
        reset_config()
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

    def test_config_reset(self):
        c1 = get_config()
        reset_config()
        c2 = get_config()
        assert c1 is not c2

    def test_config_defaults(self):
        reset_config()
        cfg = get_config()
        assert cfg.api.host in ("0.0.0.0", "127.0.0.1", "localhost")
        assert cfg.api.port == 8000
        assert cfg.dashboard.port == 8050
