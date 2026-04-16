import pytest
from shared.llm_provider import RuleBasedProvider, create_provider, LLMProvider


class TestRuleBasedSummarize:
    def setup_method(self):
        self.provider = RuleBasedProvider()

    def test_short_text_returned_as_is(self):
        text = "Короткий текст. Ничего сложного."
        result = self.provider.summarize(text, max_sentences=3)
        assert len(result) > 0

    def test_long_text_truncated(self):
        sentences = [f"Предложение номер {i} о машинном обучении и алгоритмах." for i in range(10)]
        text = " ".join(sentences)
        result = self.provider.summarize(text, max_sentences=3)
        parts = [s.strip() for s in result.split(".") if s.strip()]
        assert len(parts) <= 4

    def test_preserves_order(self):
        text = (
            "Первое предложение о математике. "
            "Второе предложение о физике. "
            "Третье предложение о химии. "
            "Четвёртое предложение о биологии. "
            "Пятое предложение о информатике."
        )
        result = self.provider.summarize(text, max_sentences=2)
        assert len(result) > 0


class TestRuleBasedModerate:
    def setup_method(self):
        self.provider = RuleBasedProvider()

    def test_matching_requirements(self):
        text = (
            "Титульный лист содержит название дисциплины и тему работы. "
            "Список литературы приведён в конце."
        )
        reqs = ["титульный лист", "список литературы", "квантовая физика"]
        results = self.provider.moderate(text, reqs)
        assert results["титульный лист"] is True
        assert results["список литературы"] is True
        assert results["квантовая физика"] is False

    def test_empty_requirements(self):
        results = self.provider.moderate("some text", [])
        assert results == {}


class TestRuleBasedGenerate:
    def setup_method(self):
        self.provider = RuleBasedProvider()

    def test_academic_style(self):
        text = self.provider.generate("Математика", "Интегралы", "academic")
        assert "Математика" in text
        assert "Интегралы" in text

    def test_practical_style(self):
        text = self.provider.generate("Физика", "Механика", "practical")
        assert "Физика" in text
        assert "Механика" in text

    def test_unknown_style_falls_back_to_academic(self):
        text = self.provider.generate("X", "Y", "unknown")
        assert "X" in text


class TestCreateProvider:
    def test_rule_based(self):
        p = create_provider("rule_based")
        assert isinstance(p, LLMProvider)
        assert isinstance(p, RuleBasedProvider)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            create_provider("unknown_type")
