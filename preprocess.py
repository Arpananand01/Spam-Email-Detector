import string
import nltk
from nltk.corpus import stopwords

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

MAX_LEN = 100
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Apply the same text cleaning used during model training."""
    if text is None:
        return ""
    cleaned = str(text).replace("Subject", "")
    cleaned = cleaned.translate(_PUNCT_TABLE)
    return " ".join(word for word in cleaned.split() if word not in _STOP_WORDS)
