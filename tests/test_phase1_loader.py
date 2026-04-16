import tempfile
import os

import shared.database as db
from agents.agent_loader.parser import parse_file
from agents.agent_loader.record_builder import build_record
from agents.agent_loader.moderator import moderate_material, init_default_requirements
from agents.agent_loader.downloader import _sanitize_filename, _extract_filename
from agents.agent_loader.pipeline import process_local_file


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


class TestSanitizeFilename:
    def test_normal(self):
        result = _sanitize_filename("лекция_по_математике.docx", "abc12345")
        assert result.endswith(".docx")
        assert "abc12345" in result

    def test_special_chars(self):
        result = _sanitize_filename("file (1) [copy].pdf", "aa11bb22")
        assert result.endswith(".pdf")
        assert "aa11bb22" in result

    def test_dot_only_name(self):
        result = _sanitize_filename(".pdf", "xx")
        assert result.startswith("xx_")
        assert len(result) > 3


class TestExtractFilename:
    def test_with_path(self):
        from urllib.parse import urlparse
        parsed = urlparse("http://example.com/files/lecture.docx")
        name = _extract_filename(parsed, "http://example.com/files/lecture.docx")
        assert name == "lecture.docx"

    def test_without_extension(self):
        from urllib.parse import urlparse
        parsed = urlparse("http://example.com/page")
        name = _extract_filename(parsed, "http://example.com/page")
        assert name.endswith(".html")


class TestParseTxt:
    def test_parse_txt(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8",
        ) as f:
            f.write(
                "Тема: Основы алгоритмов\n"
                "Алгоритм — это последовательность действий."
            )
            f.flush()
            result = parse_file(f.name)
        assert "алгоритм" in result["text"].lower()
        assert result["file_type"] == "txt"
        assert result["media_descriptions"] == []
        os.unlink(f.name)

    def test_unsupported_format(self):
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"data")
        try:
            parse_file(f.name)
            assert False, "Should raise ValueError"
        except ValueError:
            pass
        finally:
            os.unlink(f.name)


class TestParseHtml:
    def test_parse_html(self):
        html = """<html><body>
        <h1>Введение в Python</h1>
        <p>Python — язык программирования.</p>
        <img src="logo.png" alt="Python logo"/>
        </body></html>"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", delete=False, encoding="utf-8",
        ) as f:
            f.write(html)
            f.flush()
            result = parse_file(f.name)
        assert "Python" in result["text"]
        assert len(result["media_descriptions"]) == 1
        assert result["file_type"] == "html"
        os.unlink(f.name)


class TestParseDocx:
    def test_parse_docx(self):
        import docx
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            doc = docx.Document()
            doc.add_paragraph("Дисциплина: Информатика")
            doc.add_paragraph("Тема: Сортировка массивов")
            doc.add_paragraph("Сортировка — это процесс упорядочивания элементов.")
            doc.save(f.name)
            result = parse_file(f.name)
        assert "Информатика" in result["text"]
        assert "Сортировка" in result["text"]
        assert result["file_type"] == "docx"
        os.unlink(f.name)


class TestRecordBuilder:
    def test_build_with_hints(self):
        record = build_record(
            text="Текст о программировании на Python",
            file_name="lecture.txt",
            subject_hint="Информатика",
            topic_hint="Python",
        )
        assert record["subject"] == "Информатика"
        assert record["topic"] == "Python"
        assert len(record["annotation"]) > 0
        assert record["text_content"] == "Текст о программировании на Python"

    def test_build_auto_extract(self):
        text = "Дисциплина: Математика\nТема: Интегралы\nОпределённый интеграл — это предел суммы."
        record = build_record(text=text, file_name="math.docx")
        assert len(record["subject"]) > 0
        assert len(record["topic"]) > 0


class TestModeration:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_moderate_full(self):
        init_default_requirements()
        mid = db.insert_material(
            subject="Информатика",
            topic="Алгоритмы",
            text_content=(
                "Введение. Данный материал посвящён изучению алгоритмов сортировки. "
                "Алгоритмы сортировки являются важной темой в информатике. "
                "Примеры: пузырьковая сортировка, быстрая сортировка. "
                "Список литературы: Кнут Д. Искусство программирования. "
                "Заключение. Алгоритмы сортировки необходимы для структурирования данных."
            ),
        )
        result = moderate_material(mid)
        assert result.material_id == mid
        assert result.total_count > 0
        assert result.overall_verdict in ("approved", "needs_review", "rejected")
        assert len(result.results) == result.total_count

        comps = db.get_compliance_for_material(mid)
        assert len(comps) == result.total_count

    def test_moderate_nonexistent_material(self):
        try:
            moderate_material(999)
            assert False, "Should raise"
        except ValueError:
            pass


class TestPipeline:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_process_local_txt(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8",
        ) as f:
            f.write(
                "Дисциплина: Физика\nТема: Механика\n"
                "Введение. Механика изучает движение тел. "
                "Примеры: свободное падение, равномерное движение. "
                "Законы Ньютона описывают основы динамики. "
                "Заключение. Механика — фундамент физики. "
                "Литература: Савельев И.В. Курс общей физики."
            )
            f.flush()
            tmp_file = f.name

        result = process_local_file(tmp_file, subject_hint="Физика")
        assert result["material_id"] >= 1
        assert result["subject"] == "Физика"
        assert result["moderation_verdict"] in ("approved", "needs_review", "rejected")
        assert result["total"] > 0

        mat = db.get_material(result["material_id"])
        assert mat is not None
        assert mat["moderation_verdict"] == result["moderation_verdict"]

        os.unlink(tmp_file)

    def test_upsert_on_same_file(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8",
        ) as f:
            f.write("Тема: Тест\nПростой тестовый документ для проверки.")
            f.flush()
            tmp_file = f.name

        r1 = process_local_file(tmp_file, subject_hint="Test")
        r2 = process_local_file(tmp_file, subject_hint="Test")
        assert r1["material_id"] == r2["material_id"]

        mat = db.get_material(r1["material_id"])
        assert mat is not None

        os.unlink(tmp_file)
