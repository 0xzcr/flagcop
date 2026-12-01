"""
Okapi BM25, the classic keyword ranking. Commit messages and diffs are full of exact
identifiers (function names, flags, error strings) that keyword search matches perfectly
and embeddings blur, which is why git-why fuses this with dense retrieval.
"""

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")

# question words carry no topic; dropping them keeps "how does X work" from matching every "how"
STOPWORDS = set(
    "a an and are as at be but by can do does did for from had has have how i if in into is it its "
    "me my no not of on or our so than that the their them then there these they this to was we "
    "were what when where which who why will with would you your".split()
)


def stem(word: str) -> str:
    """
    A deliberately light suffix strip (close to Porter's step 1a) so "phones"/"phone",
    "retries"/"retry", "fixes"/"fix" and "detected"/"detect" meet.
    """
    if len(word) <= 4:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes", "zes")):
        return word[:-2]
    if word.endswith("ing") and len(word) > 6:
        return word[:-3]
    if word.endswith("ed") and len(word) > 5:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split snake_case and camelCase, drop stopwords, stem."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ")
    words = TOKEN.findall(spaced.lower())
    return [stem(word) for word in words if word not in STOPWORDS]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(document)) for document in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        total = len(documents)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score_document(self, query_terms: list[str], index: int) -> float:
        counts = self.term_counts[index]
        length_norm = 1 - self.b + self.b * self.lengths[index] / self.average_length
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if frequency:
                score += self.idf[term] * frequency * (self.k1 + 1) / (frequency + self.k1 * length_norm)
        return score

    def scores(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        return [self.score_document(query_terms, index) for index in range(len(self.term_counts))]
