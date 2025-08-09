import re
from typing import Dict, List

try:
    from nltk.corpus import stopwords as nltk_stopwords
    import nltk
    _ = nltk_stopwords.words("english")
except Exception:
    nltk_stopwords = None


def _get_stopwords(language: str) -> set:
    if nltk_stopwords is None:
        return {
            "the", "a", "an", "in", "on", "and", "or", "is", "are", "to", "of", "for",
            "with", "as", "by", "at", "from", "this", "that",
        }
    try:
        return set(nltk_stopwords.words(language))
    except Exception:
        return set(nltk_stopwords.words("english"))


def clean_text(text: str, cfg: dict) -> str:
    if cfg.get("lowercase", True):
        text = text.lower()
    if cfg.get("strip_urls", True):
        text = re.sub(r"http\S+", "", text)
    if cfg.get("strip_punctuation", True):
        text = re.sub(r"[^#\w\s]", "", text)
    if cfg.get("strip_numbers", True):
        text = re.sub(r"\d+", "", text)

    if not cfg.get("keep_hashtags", True):
        text = text.replace("#", " ")

    sw = _get_stopwords(cfg.get("stopwords", "english"))
    tokens: List[str] = [t for t in text.split() if t not in sw]
    return " ".join(tokens).strip()


def clean_texts_grouped_by_user(user_to_texts: Dict[str, List[str]], cfg: dict) -> Dict[str, List[str]]:
    cleaned: Dict[str, List[str]] = {}
    for user_id, texts in user_to_texts.items():
        cleaned[user_id] = [clean_text(t, cfg) for t in texts]
    return cleaned
