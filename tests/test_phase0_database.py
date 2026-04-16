import tempfile
import os

import shared.database as db


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


class TestSchema:
    def test_init_creates_tables(self):
        path = _fresh_db()
        import sqlite3
        conn = sqlite3.connect(path)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()]
        conn.close()
        os.unlink(path)
        assert "materials" in tables
        assert "methodological_requirements" in tables
        assert "material_compliance" in tables
        assert "model_versions" in tables
        assert "users" in tables


class TestMaterials:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_insert_and_get(self):
        mid = db.insert_material(
            subject="Математика", topic="Интегралы",
            text_content="Определённый интеграл...",
            annotation="Теория интегрирования",
            source_url="http://example.com/math.docx",
            file_type="docx",
        )
        assert mid >= 1
        mat = db.get_material(mid)
        assert mat is not None
        assert mat["subject"] == "Математика"
        assert mat["topic"] == "Интегралы"
        assert mat["is_generated"] is False
        assert isinstance(mat["media_descriptions"], list)

    def test_update(self):
        mid = db.insert_material(subject="Физика", topic="Механика", text_content="...")
        db.update_material(mid, annotation="updated", is_generated=True)
        mat = db.get_material(mid)
        assert mat["annotation"] == "updated"
        assert mat["is_generated"] is True

    def test_upsert_insert_then_update(self):
        url = "http://example.com/test.pdf"
        id1 = db.upsert_material(url, subject="A", topic="B", text_content="first")
        id2 = db.upsert_material(url, subject="A", topic="B", text_content="second")
        assert id1 == id2
        mat = db.get_material(id1)
        assert mat["text_content"] == "second"

    def test_get_all(self):
        db.insert_material(subject="S1", topic="T1", text_content="c1")
        db.insert_material(subject="S2", topic="T2", text_content="c2")
        all_m = db.get_all_materials()
        assert len(all_m) == 2

    def test_delete(self):
        mid = db.insert_material(subject="S", topic="T", text_content="c")
        db.delete_material(mid)
        assert db.get_material(mid) is None


class TestCompliance:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_compliance_flow(self):
        mid = db.insert_material(subject="S", topic="T", text_content="c")
        rid = db.insert_requirement("structure", "Наличие титульного листа")
        cid = db.set_compliance(mid, rid, True, "Титульный лист найден")
        assert cid >= 1

        comps = db.get_compliance_for_material(mid)
        assert len(comps) == 1
        assert comps[0]["is_compliant"] == 1

        db.set_compliance(mid, rid, False, "Не найден")
        comps = db.get_compliance_for_material(mid)
        assert comps[0]["is_compliant"] == 0

    def test_compliance_matrix(self):
        mid = db.insert_material(subject="Инф", topic="Алг", text_content="...")
        r1 = db.insert_requirement("content", "Наличие примеров")
        r2 = db.insert_requirement("content", "Наличие задач")
        db.set_compliance(mid, r1, True)
        db.set_compliance(mid, r2, False)
        matrix = db.get_compliance_matrix()
        assert len(matrix) == 2
        assert "subject" in matrix[0]
        assert "requirement_text" in matrix[0]


class TestModelVersions:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_insert_and_get_latest(self):
        db.insert_model_version("classifier", 1, "models/clf_v1.pkl", {"accuracy": 0.85})
        db.insert_model_version("classifier", 2, "models/clf_v2.pkl", {"accuracy": 0.91})
        latest = db.get_latest_model("classifier")
        assert latest["version"] == 2
        assert latest["metrics"]["accuracy"] == 0.91

    def test_all_versions(self):
        db.insert_model_version("clusterer", 1, "m/c1.pkl")
        db.insert_model_version("clusterer", 2, "m/c2.pkl")
        all_v = db.get_all_model_versions("clusterer")
        assert len(all_v) == 2


class TestUsers:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_insert_and_get(self):
        uid = db.insert_user("admin", "hashed_pw", "admin")
        user = db.get_user("admin")
        assert user is not None
        assert user["role"] == "admin"
        assert user["id"] == uid

    def test_get_all_users_no_password(self):
        db.insert_user("u1", "h1", "viewer")
        db.insert_user("u2", "h2", "admin")
        users = db.get_all_users()
        assert len(users) == 2
        assert "password_hash" not in users[0]
