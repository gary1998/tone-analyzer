from typing import Dict, List
from statistics import mean

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


_DEF_KEYS = ["neg", "neu", "pos", "compound"]


def compute_vader_tone(user_to_texts: Dict[str, List[str]]) -> Dict[str, Dict[str, float]]:
    analyzer = SentimentIntensityAnalyzer()
    result: Dict[str, Dict[str, float]] = {}

    for user_id, texts in user_to_texts.items():
        scores = []
        for t in texts:
            if not t or not t.strip():
                continue
            s = analyzer.polarity_scores(t)
            scores.append(s)
        if not scores:
            result[user_id] = {f"tone_vader_{k}": 0.0 for k in _DEF_KEYS}
            continue
        agg = {k: mean([s[k] for s in scores]) for k in _DEF_KEYS}
        result[user_id] = {f"tone_vader_{k}": float(v) for k, v in agg.items()}

    return result
