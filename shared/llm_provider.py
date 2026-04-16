import re
from abc import ABC, abstractmethod
from collections import Counter


class LLMProvider(ABC):
    @abstractmethod
    def summarize(self, text: str, max_sentences: int = 3) -> str:
        ...

    @abstractmethod
    def moderate(self, text: str, requirements: list[str]) -> dict[str, bool]:
        ...

    @abstractmethod
    def generate(self, subject: str, topic: str, style: str = "academic") -> str:
        ...


class RuleBasedProvider(LLMProvider):
    _STOP_WORDS = {
        "и", "в", "на", "с", "по", "для", "к", "от", "из", "о", "а", "но",
        "что", "это", "как", "не", "за", "при", "до", "так", "же", "все",
        "его", "она", "они", "мы", "вы", "он", "её", "их", "ей", "ему",
        "ее", "или", "ни", "бы", "то", "да", "нет", "уже", "ещё", "тоже",
        "был", "была", "были", "было", "быть", "будет", "будут",
        "может", "могут", "можно", "нужно", "надо", "должен",
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "must", "shall",
        "of", "in", "to", "for", "with", "on", "at", "from", "by",
        "and", "or", "but", "not", "no", "if", "then", "than",
        "this", "that", "it", "its", "as", "so",
    }

    def summarize(self, text: str, max_sentences: int = 3) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        if not sentences:
            return text[:200]
        if len(sentences) <= max_sentences:
            return " ".join(sentences)
        scored = []
        words_all = self._tokenize(text)
        freq = Counter(words_all)
        for i, sent in enumerate(sentences):
            words = self._tokenize(sent)
            score = sum(freq.get(w, 0) for w in words) / max(len(words), 1)
            if i == 0:
                score *= 1.5
            scored.append((score, i, sent))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = sorted(scored[:max_sentences], key=lambda x: x[1])
        return " ".join(t[2] for t in top)

    def moderate(self, text: str, requirements: list[str]) -> dict[str, bool]:
        text_lower = text.lower()
        text_words = set(self._tokenize(text))
        word_count = len(text.split())
        line_count = len([ln for ln in text.split("\n") if ln.strip()])
        results = {}
        for req in requirements:
            results[req] = self._check_requirement(
                req, text, text_lower, text_words, word_count, line_count,
            )
        return results

    def _check_requirement(
        self, req: str, text: str, text_lower: str,
        text_words: set, word_count: int, line_count: int,
    ) -> bool:
        rl = req.lower()
        if "структур" in rl:
            headers = len(re.findall(
                r'(?m)^(?:\d+[\.\)]\s|[IVX]+[\.\)]\s|[а-яА-Я][\.\)]\s|#{1,6}\s|Глава|Раздел|Тема)',
                text,
            ))
            return headers >= 2 or line_count >= 5
        if "введен" in rl or "вступител" in rl:
            first_500 = text_lower[:500]
            markers = [
                "введение", "вступление", "предисловие",
                "цель", "актуальность", "аннотация",
            ]
            return any(m in first_500 for m in markers) or word_count >= 50
        if "заключен" in rl or "вывод" in rl:
            last_500 = text_lower[-500:]
            markers = [
                "заключение", "вывод", "итог", "резюме",
                "подведём", "таким образом", "в результате",
            ]
            return any(m in last_500 for m in markers)
        if "объём" in rl or "объем" in rl:
            return word_count >= 100
        if "пример" in rl or "иллюстрац" in rl:
            markers = [
                "например", "пример", "рис.", "рисунок",
                "таблица", "табл.", "схема", "диаграмма", "изображен",
            ]
            return any(m in text_lower for m in markers)
        if "терминолог" in rl:
            term_patterns = [
                r'[А-Я][а-я]+\s*[-–—]\s*(?:это|есть)',
                r'(?:определение|понятие|термин)\s',
                r'«[^»]+»',
            ]
            return (
                any(re.search(p, text) for p in term_patterns)
                or word_count >= 80
            )
        if "стиль" in rl or "научн" in rl or "учебн" in rl:
            academic = [
                "является", "представляет собой",
                "следует отметить", "необходимо",
                "рассмотрим", "определяется",
                "обусловлен", "характеризуется",
                "в рамках", "в соответствии",
            ]
            hits = sum(1 for a in academic if a in text_lower)
            return hits >= 2
        if "орфограф" in rl or "ошибок" in rl or "ошибк" in rl:
            if word_count < 10:
                return False
            short_words = [
                w for w in text.split()
                if len(w) <= 2 and not w.isdigit() and w.isalpha()
            ]
            return len(short_words) / max(word_count, 1) < 0.4
        if "литератур" in rl or "источник" in rl or "библиограф" in rl:
            markers = [
                "литература", "источники", "список литературы",
                "библиография", "references",
                "список использованных",
                "ссылки", "isbn", "doi",
            ]
            return any(m in text_lower for m in markers)
        if "соответств" in rl and ("тем" in rl or "содержан" in rl):
            return word_count >= 30
        req_words = self._tokenize(req)
        if not req_words:
            return True
        matched = sum(1 for w in req_words if w in text_words or w in text_lower)
        ratio = matched / len(req_words)
        return ratio >= 0.3

    def generate(self, subject: str, topic: str, style: str = "academic") -> str:
        templates = {
            "academic": (
                f"{topic} является важной темой в рамках дисциплины «{subject}». "
                f"Данный материал посвящён изучению основных аспектов темы «{topic}». "
                f"В ходе освоения данной темы обучающиеся получат знания о ключевых "
                f"понятиях и методах, связанных с «{topic}». "
                f"Материал разработан в соответствии с требованиями учебной программы "
                f"по дисциплине «{subject}»."
            ),
            "practical": (
                f"Практическое занятие по теме «{topic}» (дисциплина «{subject}»). "
                f"Цель занятия: закрепление теоретических знаний по теме «{topic}» "
                f"и формирование практических навыков. "
                f"Задания направлены на развитие компетенций в области «{subject}»."
            ),
        }
        return templates.get(style, templates["academic"])

    def _tokenize(self, text: str) -> list[str]:
        words = re.findall(r'[а-яёa-z0-9]+', text.lower())
        return [w for w in words if w not in self._STOP_WORDS and len(w) > 2]


def create_provider(provider_type: str = "rule_based") -> LLMProvider:
    if provider_type == "rule_based":
        return RuleBasedProvider()
    raise ValueError(f"Unknown provider type: {provider_type}")
