import tempfile
import os

import pandas as pd
import numpy as np

import shared.database as db
from shared.llm_provider import RuleBasedProvider
from shared.models import (
    MaterialCreate, MaterialResponse, TrajectoryRequest, TrajectoryResponse,
    ClusteringResult, TimeEstimation,
)


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


class TestDatabaseEdgeCases:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_get_nonexistent_material(self):
        assert db.get_material(999) is None

    def test_get_nonexistent_user(self):
        assert db.get_user("nonexistent") is None

    def test_get_latest_model_nonexistent(self):
        assert db.get_latest_model("no_such_model") is None

    def test_get_all_model_versions_empty(self):
        assert db.get_all_model_versions("no_such_model") == []

    def test_update_material_empty_fields(self):
        mid = db.insert_material(subject="S", topic="T", text_content="C")
        db.update_material(mid)
        mat = db.get_material(mid)
        assert mat["subject"] == "S"

    def test_insert_material_with_media(self):
        mid = db.insert_material(
            subject="A", topic="B", text_content="C",
            media_descriptions=["img1.png", "img2.jpg"],
        )
        mat = db.get_material(mid)
        assert len(mat["media_descriptions"]) == 2
        assert mat["media_descriptions"][0] == "img1.png"

    def test_update_material_media_list(self):
        mid = db.insert_material(subject="A", topic="B", text_content="C")
        db.update_material(mid, media_descriptions=["new_img.png"])
        mat = db.get_material(mid)
        assert mat["media_descriptions"] == ["new_img.png"]

    def test_insert_requirement_duplicate(self):
        r1 = db.insert_requirement("cat", "same text")
        r2 = db.insert_requirement("cat", "same text")
        assert r1 == r2

    def test_compliance_upsert(self):
        mid = db.insert_material(subject="S", topic="T", text_content="C")
        rid = db.insert_requirement("structure", "Test req")
        db.set_compliance(mid, rid, True, "ok")
        db.set_compliance(mid, rid, False, "changed")
        comps = db.get_compliance_for_material(mid)
        assert len(comps) == 1
        assert comps[0]["is_compliant"] == 0
        assert comps[0]["details"] == "changed"

    def test_get_all_materials_empty(self):
        assert db.get_all_materials() == []

    def test_get_all_requirements_empty(self):
        assert db.get_all_requirements() == []

    def test_delete_nonexistent(self):
        db.delete_material(9999)

    def test_model_version_metrics_json(self):
        db.insert_model_version("m", 1, "p.pkl", {"f1": 0.9, "acc": 0.85}, "hash1")
        latest = db.get_latest_model("m")
        assert latest["metrics"]["f1"] == 0.9
        assert latest["data_hash"] == "hash1"

    def test_upsert_new_url(self):
        mid = db.upsert_material("http://new.url", subject="S", topic="T", text_content="C")
        assert mid >= 1
        mat = db.get_material(mid)
        assert mat["source_url"] == "http://new.url"


class TestLLMEdgeCases:

    def setup_method(self):
        self.provider = RuleBasedProvider()

    def test_summarize_empty(self):
        result = self.provider.summarize("")
        assert isinstance(result, str)

    def test_summarize_very_short(self):
        result = self.provider.summarize("Hi.")
        assert isinstance(result, str)

    def test_moderate_empty_text(self):
        results = self.provider.moderate("", ["наличие структуры"])
        assert isinstance(results, dict)
        assert len(results) == 1

    def test_moderate_empty_requirement(self):
        results = self.provider.moderate("Текст материала", [""])
        assert results[""] is True

    def test_generate_unknown_style(self):
        text = self.provider.generate("X", "Y", "nonexistent_style")
        assert "X" in text
        assert "Y" in text

    def test_tokenize_strips_stopwords(self):
        words = self.provider._tokenize("и в на с по для к от из о")
        assert len(words) == 0

    def test_tokenize_keeps_meaningful(self):
        words = self.provider._tokenize("алгоритмы сортировки программирование")
        assert "алгоритмы" in words
        assert "сортировки" in words


class TestModelsEdgeCases:

    def test_material_create_defaults(self):
        m = MaterialCreate(subject="S", topic="T", text_content="C")
        assert m.annotation == ""
        assert m.source_url == ""
        assert m.media_descriptions == []
        assert m.is_generated is False

    def test_material_response_nullable_fields(self):
        m = MaterialResponse(
            id=1, subject="S", topic="T", text_content="C",
            annotation="", moderation_verdict="pending",
            source_url="", file_type="txt",
            media_descriptions=[], class_type="",
            is_generated=False, has_previous=False, has_next=False,
        )
        assert m.previous_material_id is None
        assert m.cluster_parallel is None
        assert m.complexity_level is None
        assert m.estimated_time_hours is None

    def test_trajectory_request_defaults(self):
        r = TrajectoryRequest(subject="Math")
        assert r.goal == ""
        assert r.available_hours == 0.0

    def test_time_estimation_defaults(self):
        t = TimeEstimation(material_id=1, estimated_hours=1.5)
        assert t.confidence == 0.0


class TestPipelineBugFix:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_process_local_file_no_double_source_url(self):
        from agents.agent_loader.pipeline import process_local_file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("Тема: Тест\nТекстовый документ для проверки бага.")
            f.flush()
            tmp_file = f.name
        try:
            result = process_local_file(tmp_file, subject_hint="Тест")
            assert result["material_id"] >= 1
        finally:
            os.unlink(tmp_file)


class TestRecordBuilderEdgeCases:

    def test_build_record_no_hints_minimal(self):
        from agents.agent_loader.record_builder import build_record
        record = build_record(text="X", file_name="a.txt")
        assert "subject" in record
        assert "topic" in record
        assert "annotation" in record
        assert record["text_content"] == "X"

    def test_extract_subject_from_text(self):
        from agents.agent_loader.record_builder import _extract_subject
        result = _extract_subject('Дисциплина: «Информатика»\nТекст', "f.docx")
        assert "Информатика" in result

    def test_extract_topic_from_text(self):
        from agents.agent_loader.record_builder import _extract_topic
        result = _extract_topic('Тема: «Алгоритмы»\nТекст', "f.docx")
        assert "Алгоритм" in result

    def test_clean_filename(self):
        from agents.agent_loader.record_builder import _clean_filename
        assert _clean_filename("test.docx") == "test"
        assert _clean_filename(".pdf") == "Без названия"


class TestDatasetEdgeCases:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_build_empty_dataset(self):
        df = __import__(
            "agents.agent_dataset.dataset_builder",
            fromlist=["build_dataset"],
        ).build_dataset()
        assert df.empty

    def test_feature_analysis_empty(self):
        from agents.agent_dataset.feature_analysis import analyze_features
        result = analyze_features(pd.DataFrame())
        assert result["features"] == []
        assert result["importance"] == {}

    def test_describe_empty(self):
        from agents.agent_dataset.feature_analysis import describe_dataset
        assert "пуст" in describe_dataset(pd.DataFrame())

    def test_linker_no_materials(self):
        from agents.agent_dataset.linker import link_sequential_materials
        assert link_sequential_materials() == 0

    def test_get_chain_nonexistent(self):
        from agents.agent_dataset.linker import get_chain
        assert get_chain(9999) == []

    def test_visualizations_empty(self):
        from agents.agent_dataset.visualizations import (
            plot_subjects_distribution, plot_feature_importance,
        )
        assert plot_subjects_distribution(pd.DataFrame(), "x.png") == ""
        assert plot_feature_importance({}, "x.png") == ""


class TestClusteringEdgeCases:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def _insert(self, n=6):
        for i in range(n):
            text = f"Материал номер {i}. " * (10 + i * 5)
            mid = db.insert_material(
                subject=["Математика", "Физика", "Информатика"][i % 3],
                topic=f"Тема {i}", text_content=text,
            )
            rid = db.insert_requirement("structure", f"Требование {i % 3}")
            db.set_compliance(mid, rid, i % 2 == 0)

    def test_cluster_with_fewer_points_than_clusters(self):
        db.insert_material("Математика", "T1", "Текст один " * 10)
        db.insert_material("Физика", "T2", "Текст два " * 10)
        from agents.agent_dataset.dataset_builder import build_dataset
        from agents.agent_clusterer.clustering import cluster_parallel
        rid = db.insert_requirement("s", "req")
        db.set_compliance(1, rid, True)
        db.set_compliance(2, rid, False)
        df = build_dataset()
        result = cluster_parallel(df, n_clusters=5)
        assert result.n_clusters == 2
        assert len(result.labels) == 2

    def test_evaluate_quality_medium(self):
        from agents.agent_clusterer.clustering import evaluate_quality
        r = ClusteringResult(strategy="t", n_clusters=2, labels=[0, 1], silhouette=0.35)
        assert "Удовлетворительное" in evaluate_quality(r)


class TestContinuousEdgeCases:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_detect_drift_same_data(self):
        from agents.agent_continuous.continuous import detect_drift
        np.random.seed(42)
        data = pd.DataFrame({
            "text_length": np.random.normal(500, 50, 100),
            "word_count": np.random.normal(100, 10, 100),
        })
        result = detect_drift(data, data)
        assert result["drift_detected"] is False
        assert result["drift_share"] == 0.0

    def test_detect_drift_different_data(self):
        from agents.agent_continuous.continuous import detect_drift
        np.random.seed(42)
        ref = pd.DataFrame({
            "text_length": np.random.normal(100, 10, 100),
            "word_count": np.random.normal(50, 5, 100),
        })
        cur = pd.DataFrame({
            "text_length": np.random.normal(1000, 10, 100),
            "word_count": np.random.normal(500, 5, 100),
        })
        result = detect_drift(ref, cur)
        assert result["drift_detected"] is True
        assert result["drift_share"] > 0.5

    def test_check_and_retrain_not_enough(self):
        from agents.agent_continuous.continuous import check_and_retrain
        db.insert_material("S", "T", "text")
        result = check_and_retrain()
        assert result["status"] == "skip"

    def test_retrain_all_if_needed(self):
        from agents.agent_continuous.continuous import retrain_all_if_needed
        result = retrain_all_if_needed()
        assert "parallel_model" in result
        assert result["parallel_model"]["status"] == "skip"


class TestPredictorEdgeCases:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_estimate_time_min_floor(self):
        from agents.agent_predictor.predictor import estimate_time
        mid = db.insert_material("S", "T", "коротко")
        r = estimate_time(mid)
        assert r.estimated_hours >= 0.1

    def test_trajectory_with_available_hours_limit(self):
        from agents.agent_predictor.predictor import build_trajectory, estimate_time
        for i in range(10):
            mid = db.insert_material("Математика", f"Тема {i}", "слово " * 500)
            db.update_material(mid, complexity_level="средний")
            estimate_time(mid)
        req = TrajectoryRequest(subject="Математика", available_hours=1.0)
        traj = build_trajectory(req)
        assert traj.total_hours <= 1.0 * 1.2 + 1.0

    def test_trajectory_easy_complexity(self):
        from agents.agent_predictor.predictor import build_trajectory, estimate_time
        for i, level in enumerate(["начальный", "средний", "продвинутый"]):
            mid = db.insert_material("Физика", f"Тема {i}", "текст " * 100)
            db.update_material(mid, complexity_level=level)
            estimate_time(mid)
        req = TrajectoryRequest(subject="Физика", preferred_complexity="easy")
        traj = build_trajectory(req)
        for m in traj.materials:
            assert m.complexity_level in ["начальный", "средний"]

    def test_trajectory_hard_complexity(self):
        from agents.agent_predictor.predictor import build_trajectory, estimate_time
        for i, level in enumerate(["начальный", "средний", "продвинутый"]):
            mid = db.insert_material("Физика", f"Тема {i}", "текст " * 100)
            db.update_material(mid, complexity_level=level)
            estimate_time(mid)
        req = TrajectoryRequest(subject="Физика", preferred_complexity="hard")
        traj = build_trajectory(req)
        for m in traj.materials:
            assert m.complexity_level in ["средний", "продвинутый"]

    def test_visualize_time_empty(self):
        from agents.agent_predictor.predictor import visualize_time_estimates
        result = visualize_time_estimates(tempfile.mktemp(suffix=".png"))
        assert result == ""

    def test_visualize_trajectory_empty(self):
        from agents.agent_predictor.predictor import visualize_trajectory
        traj = TrajectoryResponse(subject="X", materials=[], total_hours=0.0)
        result = visualize_trajectory(traj, "unused.png")
        assert result == ""


class TestReportEdgeCases:

    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_report_v_mentions_ks_test(self):
        from shared.report_utils import generate_report_v
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_v(out)
            text = open(path, encoding="utf-8").read()
            assert "KS-test" in text
            assert "Evidently" not in text
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_report_b_no_division_by_zero(self):
        from shared.report_utils import generate_report_b
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_b(out)
            text = open(path, encoding="utf-8").read()
            assert "МОДУЛЯ Б" in text
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_report_a_with_importance(self):
        from agents.agent_loader.moderator import init_default_requirements, moderate_material
        from shared.report_utils import generate_report_a
        init_default_requirements()
        for i in range(3):
            mid = db.insert_material("Математика", f"Тема {i}", "Текст " * (50 + i * 20))
            moderate_material(mid)
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_a(out)
            text = open(path, encoding="utf-8").read()
            assert "Всего материалов: 3" in text
            assert "ЗНАЧИМОСТЬ ПРИЗНАКОВ" in text
        finally:
            if os.path.exists(out):
                os.unlink(out)
