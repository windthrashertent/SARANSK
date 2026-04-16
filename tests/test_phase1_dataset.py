import tempfile
import os

import pandas as pd

import shared.database as db
from agents.agent_dataset.dataset_builder import build_dataset, save_dataset, load_dataset
from agents.agent_dataset.feature_analysis import analyze_features, describe_dataset
from agents.agent_dataset.linker import link_sequential_materials, get_chain
from agents.agent_dataset.visualizations import (
    plot_moderation_distribution, plot_text_length_histogram,
)


def _fresh_db():
    tmp = tempfile.mktemp(suffix=".sqlite")
    db.init_db(tmp)
    return tmp


def _seed_materials():
    from agents.agent_loader.moderator import init_default_requirements
    init_default_requirements()
    for i in range(5):
        db.insert_material(
            subject="Математика" if i < 3 else "Физика",
            topic=f"Тема {i+1}",
            text_content=f"Содержание материала номер {i+1}. " * 20,
            file_type="docx",
            is_generated=(i == 4),
            class_type="лекция" if i % 2 == 0 else "практика",
        )


class TestDatasetBuilder:
    def setup_method(self):
        self.path = _fresh_db()
        _seed_materials()

    def teardown_method(self):
        os.unlink(self.path)

    def test_build_dataset(self):
        df = build_dataset()
        assert len(df) == 5
        assert "id" in df.columns
        assert "subject" in df.columns
        assert "text_length" in df.columns
        assert "word_count" in df.columns
        assert "compliance_ratio" in df.columns

    def test_save_and_load(self):
        df = build_dataset()
        tmp_csv = tempfile.mktemp(suffix=".csv")
        save_dataset(df, tmp_csv)
        df2 = load_dataset(tmp_csv)
        assert len(df2) == len(df)
        assert list(df2.columns) == list(df.columns)
        os.unlink(tmp_csv)

    def test_empty_db(self):
        db.init_db(tempfile.mktemp(suffix=".sqlite"))
        df = build_dataset()
        assert df.empty


class TestFeatureAnalysis:
    def setup_method(self):
        self.path = _fresh_db()
        _seed_materials()

    def teardown_method(self):
        os.unlink(self.path)

    def test_analyze(self):
        df = build_dataset()
        result = analyze_features(df)
        assert "features" in result
        assert "importance" in result
        assert "stats" in result
        assert len(result["features"]) > 0
        assert "text_length" in result["stats"]

    def test_describe(self):
        df = build_dataset()
        desc = describe_dataset(df)
        assert "Записей: 5" in desc
        assert "Математика" in desc


class TestLinker:
    def setup_method(self):
        self.path = _fresh_db()
        _seed_materials()

    def teardown_method(self):
        os.unlink(self.path)

    def test_link_all(self):
        linked = link_sequential_materials()
        assert linked > 0

        m1 = db.get_material(1)
        assert m1["has_next"] is True

    def test_link_by_subject(self):
        linked = link_sequential_materials(subject="Математика")
        assert linked > 0

    def test_get_chain(self):
        link_sequential_materials()
        chain = get_chain(1)
        assert len(chain) >= 1
        assert chain[0]["id"] == 1


class TestVisualizations:
    def setup_method(self):
        self.path = _fresh_db()
        _seed_materials()

    def teardown_method(self):
        os.unlink(self.path)

    def test_plot_moderation(self):
        df = build_dataset()
        tmp = tempfile.mktemp(suffix=".png")
        result = plot_moderation_distribution(df, tmp)
        assert os.path.exists(result)
        os.unlink(tmp)

    def test_plot_text_length(self):
        df = build_dataset()
        tmp = tempfile.mktemp(suffix=".png")
        result = plot_text_length_histogram(df, tmp)
        assert os.path.exists(result)
        os.unlink(tmp)

    def test_empty_df(self):
        result = plot_moderation_distribution(pd.DataFrame(), "unused.png")
        assert result == ""
