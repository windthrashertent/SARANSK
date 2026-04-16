import tempfile
from pathlib import Path
from fastapi.testclient import TestClient

from shared import database as db
from shared.config import reset_config


def _fresh_db():
    p = tempfile.mktemp(suffix=".sqlite")
    db.init_db(p)
    return p


class TestFastAPI:
    def setup_method(self):
        reset_config()
        self.db_path = _fresh_db()
        from agents.agent_api.app import app, _models
        _models.clear()
        self.client = TestClient(app)

    def test_list_materials_empty(self):
        resp = self.client.get("/materials")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_create_material(self):
        body = {
            "subject": "Математика",
            "topic": "Алгебра",
            "text_content": "Содержание материала",
        }
        resp = self.client.post("/materials", json=body)
        assert resp.status_code == 201
        data = resp.json()
        assert data["subject"] == "Математика"
        assert data["topic"] == "Алгебра"
        assert data["id"] > 0

    def test_create_material_validation_error(self):
        resp = self.client.post("/materials", json={"subject": "X"})
        assert resp.status_code == 422

    def test_get_material_by_id(self):
        mid = db.insert_material(subject="Физика", topic="Механика", text_content="Текст")
        resp = self.client.get(f"/materials/{mid}")
        assert resp.status_code == 200
        assert resp.json()["subject"] == "Физика"

    def test_get_material_not_found(self):
        resp = self.client.get("/materials/999")
        assert resp.status_code == 404

    def test_list_materials_multiple(self):
        db.insert_material(subject="A", topic="T1", text_content="X")
        db.insert_material(subject="B", topic="T2", text_content="Y")
        resp = self.client.get("/materials")
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    def test_clusters_parallel(self):
        mid = db.insert_material(subject="A", topic="T", text_content="X")
        db.update_material(mid, cluster_parallel=0)
        resp = self.client.get("/clusters/parallel?cluster_id=0")
        assert resp.status_code == 200
        assert len(resp.json()) == 1

    def test_clusters_invalid_strategy(self):
        resp = self.client.get("/clusters/unknown")
        assert resp.status_code == 400

    def test_clusters_sequential_empty(self):
        resp = self.client.get("/clusters/sequential?cluster_id=99")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_trajectory_endpoint(self):
        db.insert_material(
            subject="Математика", topic="Алгебра",
            text_content=" ".join(["слово"] * 200),
        )
        body = {
            "subject": "Математика",
            "available_hours": 0,
            "preferred_complexity": "medium",
        }
        resp = self.client.post("/trajectory", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert data["subject"] == "Математика"
        assert "materials" in data

    def test_trajectory_empty_subject(self):
        body = {"subject": "НеСуществует"}
        resp = self.client.post("/trajectory", json=body)
        assert resp.status_code == 200
        assert resp.json()["materials"] == []

    def test_time_estimation(self):
        mid = db.insert_material(
            subject="A", topic="T",
            text_content=" ".join(["слово"] * 500),
        )
        resp = self.client.get(f"/time/{mid}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["estimated_hours"] > 0

    def test_time_not_found(self):
        resp = self.client.get("/time/999")
        assert resp.status_code == 404

    def test_models_endpoint(self):
        resp = self.client.get("/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "loaded" in data
        assert "count" in data

    def test_create_full_material(self):
        body = {
            "subject": "Химия",
            "topic": "Органика",
            "text_content": "Содержание",
            "annotation": "Аннотация",
            "source_url": "http://example.com",
            "file_type": "pdf",
            "media_descriptions": ["рис.1"],
            "class_type": "лекция",
            "is_generated": True,
        }
        resp = self.client.post("/materials", json=body)
        assert resp.status_code == 201
        data = resp.json()
        assert data["annotation"] == "Аннотация"
        assert data["is_generated"] is True
        assert data["media_descriptions"] == ["рис.1"]


class TestVKBot:
    def setup_method(self):
        reset_config()
        _fresh_db()

    def test_bot_creation(self):
        from agents.agent_vkbot.bot import get_bot
        import agents.agent_vkbot.bot as bot_module
        bot_module.bot = None
        b = get_bot()
        assert b is not None

    def test_main_keyboard(self):
        from agents.agent_vkbot.bot import _main_keyboard
        import json
        kb_json = _main_keyboard()
        kb = json.loads(kb_json)
        assert "buttons" in kb
        button_labels = []
        for row in kb["buttons"]:
            for btn in row:
                action = btn.get("action", {})
                button_labels.append(action.get("label", ""))
        assert "Оценка материала" in button_labels
        assert "Последовательное изучение" in button_labels
        assert "Уровень сложности" in button_labels
        assert "Время освоения" in button_labels
        assert "Траектория" in button_labels

    def test_format_material_short(self):
        from agents.agent_vkbot.bot import _format_material_short
        m = {
            "id": 1,
            "subject": "Математика",
            "topic": "Алгебра",
            "class_type": "лекция",
            "moderation_verdict": "approved",
            "complexity_level": "средний",
            "estimated_time_hours": 2.5,
        }
        text = _format_material_short(m)
        assert "Математика" in text
        assert "approved" in text
        assert "средний" in text
        assert "2.5" in text

    def test_format_material_minimal(self):
        from agents.agent_vkbot.bot import _format_material_short
        m = {
            "id": 1,
            "subject": "X",
            "topic": "Y",
            "class_type": "",
            "moderation_verdict": "pending",
        }
        text = _format_material_short(m)
        assert "X" in text
        assert "pending" in text

    def test_keyboard_has_rows(self):
        from agents.agent_vkbot.bot import _main_keyboard
        import json
        kb = json.loads(_main_keyboard())
        assert len(kb["buttons"]) == 3


class TestReportG:
    def setup_method(self):
        reset_config()
        _fresh_db()

    def test_generate_report_g(self):
        from shared.report_utils import generate_report_g
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_g(out)
        text = Path(path).read_text(encoding="utf-8")
        assert "ОТЧЁТ МОДУЛЯ Г" in text
        assert "FastAPI" in text
        assert "VK-БОТ" in text
        assert "vkbottle" in text

    def test_report_g_with_data(self):
        from shared.report_utils import generate_report_g
        db.insert_material(subject="A", topic="T", text_content="X")
        db.insert_model_version("parallel_model", 1, "m.pkl", {"f1": 0.9}, "abc")
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_g(out)
        text = Path(path).read_text(encoding="utf-8")
        assert "Материалов: 1" in text
        assert "parallel_model" in text

    def test_report_g_endpoints_listed(self):
        from shared.report_utils import generate_report_g
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_g(out)
        text = Path(path).read_text(encoding="utf-8")
        assert "GET /materials" in text
        assert "POST /trajectory" in text
        assert "GET /time/{id}" in text

    def test_report_g_bot_commands_listed(self):
        from shared.report_utils import generate_report_g
        out = tempfile.mktemp(suffix=".txt")
        path = generate_report_g(out)
        text = Path(path).read_text(encoding="utf-8")
        assert "Оценка материала" in text
        assert "Траектория" in text
        assert "Время освоения" in text


class TestDocumentation:
    def test_app_documentation_exists(self):
        p = Path(__file__).resolve().parent.parent / "docs" / "app_documentation.md"
        assert p.exists()
        text = p.read_text(encoding="utf-8")
        assert "Архитектура" in text
        assert "agent_api" in text
        assert "agent_vkbot" in text

    def test_api_documentation_exists(self):
        p = Path(__file__).resolve().parent.parent / "docs" / "api_documentation.md"
        assert p.exists()
        text = p.read_text(encoding="utf-8")
        assert "GET /materials" in text
        assert "POST /trajectory" in text
        assert "FastAPI" in text
        assert "Pydantic" in text
