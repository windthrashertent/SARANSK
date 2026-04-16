import tempfile
import os

import shared.database as db
from agents.agent_loader.moderator import init_default_requirements, moderate_material
from agents.agent_generator.gap_analysis import gap_analysis
from agents.agent_generator.generator import generate_materials


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


def _seed_with_moderation():
    init_default_requirements()
    mid = db.insert_material(
        subject="Информатика",
        topic="Алгоритмы",
        text_content="Короткий текст без структуры.",
    )
    moderate_material(mid)
    return mid


class TestGapAnalysis:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        os.unlink(self.path)

    def test_finds_gaps(self):
        _seed_with_moderation()
        gaps = gap_analysis()
        assert len(gaps) > 0
        assert "subject" in gaps[0]
        assert "requirement_text" in gaps[0]
        assert gaps[0]["coverage_ratio"] < 0.5

    def test_no_materials(self):
        gaps = gap_analysis()
        assert gaps == []


class TestGenerator:
    def setup_method(self):
        self.path = _fresh_db()

    def teardown_method(self):
        os.unlink(self.path)

    def test_generate_from_gaps(self):
        _seed_with_moderation()
        gaps = gap_analysis()
        results = generate_materials(gaps, max_per_gap=1)
        assert len(results) > 0
        for r in results:
            assert r["material_id"] >= 1
            assert r["verdict"] in ("approved", "needs_review", "rejected")

        mat = db.get_material(results[0]["material_id"])
        assert mat["is_generated"] is True

    def test_empty_gaps(self):
        results = generate_materials([])
        assert results == []

    def test_generated_materials_in_db(self):
        _seed_with_moderation()
        gaps = gap_analysis()
        generate_materials(gaps, max_per_gap=1)
        all_m = db.get_all_materials()
        generated = [m for m in all_m if m["is_generated"]]
        assert len(generated) > 0
