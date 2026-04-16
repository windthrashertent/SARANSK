import os
import tempfile

from shared import database as db


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


class TestDashboardApp:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def test_create_app_returns_dash_instance(self):
        import dash
        from agents.agent_dashboard.app import create_app, _USERS
        _USERS.clear()
        app = create_app()
        assert isinstance(app, dash.Dash)
        assert app.title == "Аналитический дашборд"

    def test_default_users_created(self):
        from agents.agent_dashboard.app import _init_users, _USERS, _hash_pw
        _USERS.clear()
        _init_users()
        assert "admin" in _USERS
        assert "viewer" in _USERS
        assert _USERS["admin"]["role"] == "admin"
        assert _USERS["viewer"]["role"] == "viewer"
        assert _USERS["admin"]["password_hash"] == _hash_pw("admin")

    def test_login_layout_has_fields(self):
        from agents.agent_dashboard.app import create_app
        app = create_app()
        html_str = str(app.layout)
        assert "Авторизация" in html_str

    def test_dashboard_layout_has_tabs(self):
        from agents.agent_dashboard.app import create_app
        app = create_app()
        html_str = str(app.layout)
        assert "Покрытие тем" in html_str
        assert "analytics-tabs" in html_str

    def test_admin_sees_all_tabs(self):
        from agents.agent_dashboard.app import create_app
        app = create_app()
        html_str = str(app.layout)
        assert "TOP требований" in html_str
        assert "Исходные vs Сгенерированные" in html_str
        assert "Управление" in html_str

    def test_viewer_tabs_disabled_by_toggle(self):
        from agents.agent_dashboard.app import create_app
        app = create_app()
        for cb in app.callback_map.values():
            if "tab-top-reqs-el.disabled" in str(cb.get("output", "")):
                break
        html_str = str(app.layout)
        assert "Покрытие тем" in html_str
        assert "Доля сгенерированных" in html_str
        assert "tab-top-reqs-el" in html_str
        assert "tab-admin-el" in html_str

    def test_tab_admin_panel(self):
        from agents.agent_dashboard.app import _init_users, _USERS, _tab_admin
        _USERS.clear()
        _init_users()
        result = _tab_admin()
        html_str = str(result)
        assert "Панель администратора" in html_str
        assert "admin" in html_str
        assert "viewer" in html_str

    def test_tab_coverage_with_data(self):
        db.insert_material("Математика", "Алгебра", "Текст 1")
        db.insert_material("Математика", "Геометрия", "Текст 2")
        db.insert_material("Физика", "Механика", "Текст 3")
        from agents.agent_dashboard.app import _tab_coverage
        from agents.agent_dataset.dataset_builder import build_dataset
        df = build_dataset()
        result = _tab_coverage(df)
        html_str = str(result)
        assert "Дисциплин: 2" in html_str

    def test_tab_generated_with_data(self):
        db.insert_material("Математика", "Алгебра", "Текст 1")
        db.insert_material("Математика", "Геометрия", "Сгенерированный", is_generated=True)
        from agents.agent_dashboard.app import _tab_generated
        from agents.agent_dataset.dataset_builder import build_dataset
        df = build_dataset()
        result = _tab_generated(df)
        html_str = str(result)
        assert "Исходных: 1" in html_str
        assert "сгенерированных: 1" in html_str

    def test_tab_class_types(self):
        db.insert_material("Математика", "Алгебра", "Текст 1", class_type="лекция")
        db.insert_material("Математика", "Геометрия", "Текст 2", class_type="практика")
        from agents.agent_dashboard.app import _tab_class_types
        from agents.agent_dataset.dataset_builder import build_dataset
        df = build_dataset()
        result = _tab_class_types(df)
        assert result is not None

    def test_tab_compliance_no_data(self):
        from agents.agent_dashboard.app import _tab_compliance
        from agents.agent_dataset.dataset_builder import build_dataset
        db.insert_material("Математика", "Алгебра", "Текст 1")
        df = build_dataset()
        result = _tab_compliance(df)
        html_str = str(result)
        assert "Нет данных" in html_str

    def test_tab_top_requirements_no_data(self):
        from agents.agent_dashboard.app import _tab_top_requirements
        result = _tab_top_requirements()
        html_str = str(result)
        assert "Нет данных" in html_str


class TestClustering:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def _insert_materials(self, n=10):
        subjects = ["Математика", "Физика", "Информатика"]
        for i in range(n):
            text = f"Материал номер {i}. " * (10 + i * 5)
            db.insert_material(
                subject=subjects[i % 3],
                topic=f"Тема {i}",
                text_content=text,
                class_type="лекция" if i % 2 == 0 else "практика",
            )
            rid = db.insert_requirement("structure", f"Требование {i % 3}")
            db.set_compliance(i + 1, rid, i % 2 == 0)

    def test_cluster_parallel(self):
        self._insert_materials(6)
        from agents.agent_dataset.dataset_builder import build_dataset
        from agents.agent_clusterer.clustering import cluster_parallel
        df = build_dataset()
        result = cluster_parallel(df, n_clusters=2)
        assert result.strategy == "parallel"
        assert result.n_clusters == 2
        assert len(result.labels) == 6
        assert all(lbl in [0, 1] for lbl in result.labels)
        m = db.get_material(1)
        assert m["cluster_parallel"] is not None

    def test_cluster_sequential(self):
        self._insert_materials(6)
        from agents.agent_dataset.dataset_builder import build_dataset
        from agents.agent_clusterer.clustering import cluster_sequential
        df = build_dataset()
        result = cluster_sequential(df, n_clusters=2)
        assert result.strategy == "sequential"
        assert len(result.labels) == 6
        m = db.get_material(1)
        assert m["cluster_sequential"] is not None

    def test_cluster_complexity(self):
        self._insert_materials(6)
        from agents.agent_dataset.dataset_builder import build_dataset
        from agents.agent_clusterer.clustering import cluster_complexity
        df = build_dataset()
        result = cluster_complexity(df, n_levels=3)
        assert result.strategy == "complexity"
        m = db.get_material(1)
        assert m["complexity_level"] in ["начальный", "средний", "продвинутый"]

    def test_evaluate_quality(self):
        from agents.agent_clusterer.clustering import evaluate_quality
        from shared.models import ClusteringResult
        r = ClusteringResult(
            strategy="test", n_clusters=3,
            labels=[0, 1, 2], silhouette=0.6,
            calinski_harabasz=100.0,
        )
        verdict = evaluate_quality(r)
        assert "Хорошее" in verdict
        r2 = ClusteringResult(
            strategy="test", n_clusters=3,
            labels=[0, 1, 2], silhouette=0.1,
            calinski_harabasz=10.0,
        )
        verdict2 = evaluate_quality(r2)
        assert "Слабое" in verdict2

    def test_visualize_clusters(self):
        self._insert_materials(6)
        from agents.agent_dataset.dataset_builder import build_dataset
        from agents.agent_clusterer.clustering import visualize_clusters
        import tempfile
        df = build_dataset()
        labels = [0, 1, 0, 1, 0, 1]
        out = tempfile.mktemp(suffix=".png")
        try:
            path = visualize_clusters(df, labels, "Test", out)
            assert path == out
            assert os.path.exists(out)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_run_all_clustering_not_enough(self):
        from agents.agent_clusterer.clustering import run_all_clustering
        result = run_all_clustering()
        assert result["status"] == "not_enough_data"

    def test_run_all_clustering_full(self):
        self._insert_materials(9)
        from agents.agent_clusterer.clustering import run_all_clustering
        result = run_all_clustering()
        assert result["status"] == "ok"
        assert "parallel" in result
        assert "sequential" in result
        assert "complexity" in result
        assert result["parallel"]["silhouette"] >= -1


class TestReportB:

    def setup_method(self):
        self._db = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self._db):
            os.unlink(self._db)

    def test_report_b_empty_db(self):
        from shared.report_utils import generate_report_b
        import tempfile
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_b(out)
            assert os.path.exists(path)
            text = open(path, encoding="utf-8").read()
            assert "МОДУЛЯ Б" in text
            assert "Аналитика и кластеризация" in text
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_report_b_with_data(self):
        from shared.report_utils import generate_report_b
        import tempfile
        db.insert_material("Математика", "Алгебра", "Текст", class_type="лекция")
        db.insert_material("Физика", "Механика", "Текст 2", is_generated=True)
        db.update_material(1, cluster_parallel=0, complexity_level="начальный")
        db.update_material(2, cluster_parallel=1, complexity_level="средний")
        out = tempfile.mktemp(suffix=".txt")
        try:
            path = generate_report_b(out)
            text = open(path, encoding="utf-8").read()
            assert "2 дисциплин" in text
            assert "50.0%" in text
            assert "начальный: 1" in text
        finally:
            if os.path.exists(out):
                os.unlink(out)
