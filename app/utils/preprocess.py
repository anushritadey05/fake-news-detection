import re
import logging
import nltk
from nltk.corpus import stopwords

logger = logging.getLogger(__name__)


def _ensure_nltk_data():
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        nltk.download("punkt", quiet=True)


_ensure_nltk_data()


class TextPreprocessor:
    """Preprocesses raw news text for machine learning."""

    def __init__(self):
        _ensure_nltk_data()
        self._stop_words = set(stopwords.words("english"))

    def clean_text(self, text: str) -> str:
        """Lowercase, strip URLs, numbers, punctuation and extra whitespace."""
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def remove_stopwords(self, text: str) -> str:
        """Remove English stopwords from already-cleaned text."""
        if not text:
            return text
        tokens = text.split()
        filtered = [w for w in tokens if w not in self._stop_words]
        return " ".join(filtered)

    def preprocess(self, text: str) -> str:
        """Full pipeline: clean then remove stopwords."""
        cleaned = self.clean_text(text)
        return self.remove_stopwords(cleaned)
