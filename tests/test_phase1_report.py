import tempfile
import os

import shared.database as db
from agents.agent_loader.moderator import init_default_requirements, moderate_material
from shared.report_utils import generate_report_a


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


class TestReportA:
    def setup_method(self):
        self.path = _fresh_db()
        init_default_requirements()
        mid = db.insert_material(
            subject="Информатика", topic="Алгоритмы",
            text_content="Введение в алгоритмы. " * 30,
        )
        moderate_material(mid)

    def teardown_method(self):
        os.unlink(self.path)

    def test_generates_report(self):
        tmp = tempfile.mktemp(suffix=".txt")
        path = generate_report_a(tmp)
        assert os.path.exists(path)
        text = open(path, encoding="utf-8").read()
        assert "ОТЧЁТ МОДУЛЯ А" in text
        assert "Всего материалов: 1" in text
        assert "Информатика" in text
        os.unlink(tmp)

    def test_empty_db(self):
        db.init_db(tempfile.mktemp(suffix=".sqlite"))
        tmp = tempfile.mktemp(suffix=".txt")
        path = generate_report_a(tmp)
        text = open(path, encoding="utf-8").read()
        assert "Всего материалов: 0" in text
        os.unlink(tmp)
