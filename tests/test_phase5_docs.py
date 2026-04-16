import tempfile
import os
from pathlib import Path

import shared.database as db
from agents.agent_loader.moderator import init_default_requirements, moderate_material
from shared.report_utils import (
    generate_report_d,
    generate_all_reports,
)


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


def _populate_db():
    init_default_requirements()
    for i in range(3):
        mid = db.insert_material(
            subject=["Математика", "Информатика", "Физика"][i],
            topic=f"Тема {i+1}",
            text_content=f"Текст материала номер {i+1}. " * 40,
            annotation=f"Аннотация материала {i+1}",
            class_type="лекция",
        )
        moderate_material(mid)


class TestReportD:
    def setup_method(self):
        self.path = _fresh_db()
        _populate_db()

    def teardown_method(self):
        os.unlink(self.path)

    def test_generates_report_d(self):
        tmp = tempfile.mktemp(suffix=".txt")
        path = generate_report_d(tmp)
        assert os.path.exists(path)
        text = open(path, encoding="utf-8").read()
        assert "ИТОГОВЫЙ ОТЧЁТ МОДУЛЯ Д" in text
        assert "Конец итогового отчёта" in text
        os.unlink(tmp)

    def test_report_d_contains_summary(self):
        tmp = tempfile.mktemp(suffix=".txt")
        generate_report_d(tmp)
        text = open(tmp, encoding="utf-8").read()
        assert "СВОДКА ПО МОДУЛЯМ" in text
        assert "Модуль А" in text
        assert "Модуль Б" in text
        assert "Модуль В" in text
        assert "Модуль Г" in text
        os.unlink(tmp)

    def test_report_d_material_counts(self):
        tmp = tempfile.mktemp(suffix=".txt")
        generate_report_d(tmp)
        text = open(tmp, encoding="utf-8").read()
        assert "Материалов: 3" in text
        assert "исходных: 3" in text
        assert "сгенерированных: 0" in text
        os.unlink(tmp)

    def test_report_d_empty_db(self):
        db.init_db(tempfile.mktemp(suffix=".sqlite"))
        tmp = tempfile.mktemp(suffix=".txt")
        generate_report_d(tmp)
        text = open(tmp, encoding="utf-8").read()
        assert "Материалов: 0" in text
        assert "ИТОГОВЫЙ ОТЧЁТ МОДУЛЯ Д" in text
        os.unlink(tmp)

    def test_report_d_has_tech_stack(self):
        tmp = tempfile.mktemp(suffix=".txt")
        generate_report_d(tmp)
        text = open(tmp, encoding="utf-8").read()
        assert "ТЕХНОЛОГИЧЕСКИЙ СТЕК" in text
        assert "scikit-learn" in text
        assert "FastAPI" in text
        os.unlink(tmp)

    def test_report_d_has_test_section(self):
        tmp = tempfile.mktemp(suffix=".txt")
        generate_report_d(tmp)
        text = open(tmp, encoding="utf-8").read()
        assert "ТЕСТИРОВАНИЕ" in text
        assert "pytest" in text
        assert "258" in text
        os.unlink(tmp)

    def test_report_d_creates_parent_dirs(self):
        tmp_dir = tempfile.mkdtemp()
        deep_path = os.path.join(tmp_dir, "a", "b", "report_d.txt")
        generate_report_d(deep_path)
        assert os.path.exists(deep_path)


class TestGenerateAllReports:
    def setup_method(self):
        self.path = _fresh_db()
        _populate_db()

    def teardown_method(self):
        os.unlink(self.path)

    def test_generates_five_reports(self):
        tmp_dir = tempfile.mkdtemp()
        paths = generate_all_reports(tmp_dir)
        assert len(paths) == 5
        for p in paths:
            assert os.path.exists(p)

    def test_report_names(self):
        tmp_dir = tempfile.mkdtemp()
        paths = generate_all_reports(tmp_dir)
        names = [os.path.basename(p) for p in paths]
        assert "report_a.txt" in names
        assert "report_b.txt" in names
        assert "report_v.txt" in names
        assert "report_g.txt" in names
        assert "report_d.txt" in names

    def test_all_reports_nonempty(self):
        tmp_dir = tempfile.mkdtemp()
        paths = generate_all_reports(tmp_dir)
        for p in paths:
            text = open(p, encoding="utf-8").read()
            assert len(text) > 50

    def test_all_reports_empty_db(self):
        db.init_db(tempfile.mktemp(suffix=".sqlite"))
        tmp_dir = tempfile.mkdtemp()
        paths = generate_all_reports(tmp_dir)
        assert len(paths) == 5
        for p in paths:
            assert os.path.exists(p)


class TestSystemDocumentation:
    def test_system_doc_exists(self):
        doc_path = Path(__file__).parent.parent / "docs" / "system_documentation.md"
        assert doc_path.exists()

    def test_system_doc_has_sections(self):
        doc_path = Path(__file__).parent.parent / "docs" / "system_documentation.md"
        text = doc_path.read_text(encoding="utf-8")
        assert "Общее описание" in text
        assert "Архитектура системы" in text
        assert "Описание агентов" in text
        assert "База данных" in text
        assert "ML-пайплайн" in text
        assert "Конфигурация" in text

    def test_system_doc_covers_all_agents(self):
        doc_path = Path(__file__).parent.parent / "docs" / "system_documentation.md"
        text = doc_path.read_text(encoding="utf-8")
        agents = [
            "agent_loader", "agent_dataset", "agent_generator",
            "agent_dashboard", "agent_clusterer", "agent_trainer",
            "agent_continuous", "agent_predictor", "agent_api", "agent_vkbot",
        ]
        for agent in agents:
            assert agent in text

    def test_system_doc_min_length(self):
        doc_path = Path(__file__).parent.parent / "docs" / "system_documentation.md"
        text = doc_path.read_text(encoding="utf-8")
        assert len(text) > 3000


class TestReadme:
    def test_readme_exists(self):
        readme = Path(__file__).parent.parent / "README.md"
        assert readme.exists()

    def test_readme_has_sections(self):
        readme = Path(__file__).parent.parent / "README.md"
        text = readme.read_text(encoding="utf-8")
        assert "Установка" in text
        assert "Запуск" in text
        assert "Тестирование" in text
        assert "Структура проекта" in text

    def test_readme_has_launch_commands(self):
        readme = Path(__file__).parent.parent / "README.md"
        text = readme.read_text(encoding="utf-8")
        assert "agent_api.main" in text
        assert "agent_dashboard.main" in text
        assert "agent_vkbot.main" in text

    def test_readme_has_tech_table(self):
        readme = Path(__file__).parent.parent / "README.md"
        text = readme.read_text(encoding="utf-8")
        assert "scikit-learn" in text
        assert "FastAPI" in text
        assert "vkbottle" in text

    def test_readme_min_length(self):
        readme = Path(__file__).parent.parent / "README.md"
        text = readme.read_text(encoding="utf-8")
        assert len(text) > 1000


class TestDemoScript:
    def test_demo_exists(self):
        demo = Path(__file__).parent.parent / "demo.py"
        assert demo.exists()

    def test_demo_importable(self):
        import demo
        assert hasattr(demo, "main")

    def test_demo_has_steps(self):
        demo = Path(__file__).parent.parent / "demo.py"
        text = demo.read_text(encoding="utf-8")
        for i in range(1, 11):
            assert f"step({i}" in text


class TestBuildScript:
    def test_build_exists(self):
        build_path = Path(__file__).parent.parent / "build.py"
        assert build_path.exists()

    def test_build_importable(self):
        import build
        assert hasattr(build, "build")

    def test_build_uses_pyinstaller(self):
        build_path = Path(__file__).parent.parent / "build.py"
        text = build_path.read_text(encoding="utf-8")
        assert "PyInstaller" in text
        assert "saransk" in text
