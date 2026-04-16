import struct
import tempfile
import os

import shared.database as db
from agents.agent_loader.media_analyzer import (
    is_image,
    is_video,
    analyze_image_file,
    analyze_image_bytes,
    analyze_video_file,
    describe_embedded_media,
    _dimensions_from_bytes,
)
from agents.agent_loader.moderator import (
    load_requirements_from_file,
    set_requirements_file,
    init_default_requirements,
    DEFAULT_REQUIREMENTS,
)
from agents.agent_loader.parser import parse_file
from shared.llm_provider import RuleBasedProvider


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


def _make_png(width=10, height=10) -> bytes:
    header = b'\x89PNG\r\n\x1a\n'
    ihdr_data = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    import zlib
    crc = struct.pack('>I', zlib.crc32(b'IHDR' + ihdr_data) & 0xFFFFFFFF)
    ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + crc
    iend = struct.pack('>I', 0) + b'IEND' + struct.pack('>I', zlib.crc32(b'IEND') & 0xFFFFFFFF)
    return header + ihdr + iend


class TestIsImageVideo:
    def test_image_extensions(self):
        for ext in [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"]:
            assert is_image(f"file{ext}") is True

    def test_non_image(self):
        assert is_image("file.docx") is False
        assert is_image("file.mp4") is False

    def test_video_extensions(self):
        for ext in [".mp4", ".avi", ".mkv", ".mov", ".wmv", ".webm"]:
            assert is_video(f"file{ext}") is True

    def test_non_video(self):
        assert is_video("file.png") is False
        assert is_video("file.docx") is False


class TestDimensionsFromBytes:
    def test_png_dimensions(self):
        data = _make_png(320, 240)
        w, h = _dimensions_from_bytes(data)
        assert w == 320
        assert h == 240

    def test_gif_dimensions(self):
        data = b'GIF89a' + struct.pack('<HH', 100, 50) + b'\x00' * 10
        w, h = _dimensions_from_bytes(data)
        assert w == 100
        assert h == 50

    def test_unknown_format(self):
        w, h = _dimensions_from_bytes(b'\x00\x01\x02\x03')
        assert w is None
        assert h is None


class TestAnalyzeImageFile:
    def test_basic_png(self, tmp_path):
        img_path = tmp_path / "test.png"
        img_path.write_bytes(_make_png(200, 150))
        desc = analyze_image_file(img_path)
        assert "test.png" in desc
        assert "Изображение" in desc
        assert "PNG" in desc

    def test_missing_file(self):
        desc = analyze_image_file("/nonexistent/img.png")
        assert "не найден" in desc


class TestAnalyzeImageBytes:
    def test_png_bytes(self):
        data = _make_png(64, 48)
        desc = analyze_image_bytes(data, "embedded.png")
        assert "embedded.png" in desc
        assert "64x48" in desc

    def test_small_data(self):
        desc = analyze_image_bytes(b'\x00' * 100, "tiny")
        assert "tiny" in desc


class TestAnalyzeVideoFile:
    def test_missing_file(self):
        desc = analyze_video_file("/nonexistent/vid.mp4")
        assert "не найден" in desc

    def test_existing_video_stub(self, tmp_path):
        vid = tmp_path / "test.mp4"
        vid.write_bytes(b'\x00' * 1024)
        desc = analyze_video_file(vid)
        assert "test.mp4" in desc
        assert "Видео" in desc


class TestDescribeEmbeddedMedia:
    def test_image_entries(self):
        entries = ["image: slide 1, logo.png", "image: page 2, xref 5"]
        described = describe_embedded_media(entries)
        assert len(described) == 2
        assert all("Изображение" in d or "image" in d.lower() for d in described)

    def test_non_image_passthrough(self):
        entries = ["some other entry"]
        described = describe_embedded_media(entries)
        assert described == ["some other entry"]


class TestParseImageFile:
    def test_parse_png(self, tmp_path):
        img_path = tmp_path / "diagram.png"
        img_path.write_bytes(_make_png(100, 80))
        result = parse_file(img_path)
        assert result["file_type"] == "png"
        assert len(result["media_descriptions"]) == 1
        assert "Изображение" in result["text"]

    def test_parse_video_file(self, tmp_path):
        vid = tmp_path / "lesson.mp4"
        vid.write_bytes(b'\x00' * 512)
        result = parse_file(vid)
        assert result["file_type"] == "mp4"
        assert "Видео" in result["text"]


class TestLoadRequirementsFromFile:
    def test_simple_lines(self, tmp_path):
        f = tmp_path / "reqs.txt"
        f.write_text(
            "# Комментарий\n"
            "[structure]\n"
            "Наличие оглавления\n"
            "Наличие нумерации страниц\n"
            "[content]\n"
            "Наличие формул\n",
            encoding="utf-8",
        )
        reqs = load_requirements_from_file(f)
        assert len(reqs) == 3
        assert reqs[0] == ("structure", "Наличие оглавления")
        assert reqs[2] == ("content", "Наличие формул")

    def test_pipe_format(self, tmp_path):
        f = tmp_path / "reqs.txt"
        f.write_text("academic|Научный стиль\ncontent|Наличие примеров\n", encoding="utf-8")
        reqs = load_requirements_from_file(f)
        assert len(reqs) == 2
        assert reqs[0] == ("academic", "Научный стиль")

    def test_missing_file(self):
        reqs = load_requirements_from_file("/nonexistent/file.txt")
        assert reqs == []

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        reqs = load_requirements_from_file(f)
        assert reqs == []


class TestCustomRequirementsIntegration:
    def test_custom_file_overrides_defaults(self, tmp_path):
        db_path = _fresh_db()
        req_file = tmp_path / "custom_reqs.txt"
        req_file.write_text(
            "[custom]\nПервое требование\nВторое требование\n",
            encoding="utf-8",
        )
        set_requirements_file(req_file)
        try:
            ids = init_default_requirements()
            assert len(ids) == 2
            reqs = db.get_all_requirements()
            texts = {r["requirement_text"] for r in reqs}
            assert "Первое требование" in texts
            assert "Второе требование" in texts
        finally:
            set_requirements_file(None)
            os.unlink(db_path)

    def test_fallback_to_defaults_if_file_missing(self):
        db_path = _fresh_db()
        set_requirements_file("/nonexistent/reqs.txt")
        try:
            ids = init_default_requirements()
            assert len(ids) == len(DEFAULT_REQUIREMENTS)
        finally:
            set_requirements_file(None)
            os.unlink(db_path)


class TestImprovedModerate:
    def setup_method(self):
        self.provider = RuleBasedProvider()

    def test_structure_detected(self):
        text = "1. Введение\nТекст введения.\n2. Основная часть\nТекст.\n3. Заключение\nИтоги."
        result = self.provider.moderate(text, ["Наличие чёткой структуры материала"])
        assert list(result.values())[0] is True

    def test_introduction_detected(self):
        text = "Введение. Данная работа посвящена изучению алгоритмов. " + "Текст. " * 50
        result = self.provider.moderate(text, ["Наличие введения или вступительной части"])
        assert list(result.values())[0] is True

    def test_conclusion_detected(self):
        text = "Текст. " * 50 + "Заключение. Таким образом, мы показали основные результаты."
        result = self.provider.moderate(text, ["Наличие заключения или выводов"])
        assert list(result.values())[0] is True

    def test_conclusion_missing(self):
        text = "Просто короткий текст без смысла."
        result = self.provider.moderate(text, ["Наличие заключения или выводов"])
        assert list(result.values())[0] is False

    def test_sufficient_volume(self):
        text = "Слово " * 200
        result = self.provider.moderate(text, ["Достаточный объём текстового содержания"])
        assert list(result.values())[0] is True

    def test_insufficient_volume(self):
        text = "Мало текста."
        result = self.provider.moderate(text, ["Достаточный объём текстового содержания"])
        assert list(result.values())[0] is False

    def test_examples_detected(self):
        text = "Рассмотрим алгоритм. Например, сортировка пузырьком работает так."
        result = self.provider.moderate(text, ["Наличие примеров или иллюстраций"])
        assert list(result.values())[0] is True

    def test_academic_style(self):
        text = (
            "Данный подход является перспективным. Необходимо рассмотрим основные аспекты. "
            "Объект исследования представляет собой сложную систему. "
            "Характеризуется высокой эффективностью."
        )
        result = self.provider.moderate(text, ["Научный или учебный стиль изложения"])
        assert list(result.values())[0] is True

    def test_bibliography_detected(self):
        text = "Текст работы.\nСписок литературы:\n1. Иванов А.А. Учебник. 2020.\n"
        result = self.provider.moderate(text, ["Наличие списка литературы или источников"])
        assert list(result.values())[0] is True

    def test_bibliography_missing(self):
        text = "Просто текст без ссылок на литературу."
        result = self.provider.moderate(text, ["Наличие списка литературы или источников"])
        assert list(result.values())[0] is False

    def test_terminology_detected(self):
        text = (
            "Алгоритм — это конечная последовательность действий. "
            "«Сортировка» используется повсеместно."
        )
        result = self.provider.moderate(text, ["Корректность терминологии"])
        assert list(result.values())[0] is True

    def test_custom_requirement_fallback(self):
        text = "Применение методов машинного обучения в анализе данных."
        result = self.provider.moderate(text, ["Применение методов машинного обучения"])
        assert list(result.values())[0] is True

    def test_multiple_requirements(self):
        text = (
            "Введение. Данная работа является актуальной.\n"
            + "Текст. " * 100
            + "\nЗаключение. Таким образом, задача решена.\n"
            "Список литературы:\n1. Петров Б.В. Основы ML. 2021."
        )
        reqs = [
            "Наличие введения или вступительной части",
            "Наличие заключения или выводов",
            "Достаточный объём текстового содержания",
            "Наличие списка литературы или источников",
        ]
        result = self.provider.moderate(text, reqs)
        assert all(result.values())
