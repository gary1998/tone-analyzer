from typing import Dict, List
import numpy as np


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def encode_user_corpus(
    user_to_texts: Dict[str, List[str]],
    model_name: str = "all-MiniLM-L6-v2",
    normalize_l2: bool = True,
) -> Dict[str, Dict[str, float]]:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError("sentence-transformers is required for semantic embeddings") from e

    model = SentenceTransformer(model_name)
    result: Dict[str, Dict[str, float]] = {}

    for user_id, texts in user_to_texts.items():
        if not texts:
            vec = np.zeros((384,), dtype=np.float32)
        else:
            emb = model.encode(texts)
            vec = np.mean(emb, axis=0)
        if normalize_l2:
            vec = _l2_normalize(vec)
        result[user_id] = {f"sem_{i}": float(v) for i, v in enumerate(vec.tolist())}
    return result
