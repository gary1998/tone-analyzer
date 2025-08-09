from typing import Dict, List
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def encode_behavioral_features(
    df_raw: pd.DataFrame,
    user_ids: List[str],
    columns_config: Dict[str, str],
    normalize: bool = True,
) -> Dict[str, Dict[str, float]]:
    if not columns_config:
        return {}

    df = df_raw.copy()
    df.columns = [c.lower() for c in df.columns]

    feature_names = list(columns_config.keys())
    mapped_cols = [columns_config[k].lower() for k in feature_names]

    rows = []
    for uid in user_ids:
        sub = df[df["user_id"].astype(str) == str(uid)]
        if sub.empty:
            rows.append([0.0] * len(mapped_cols))
        else:
            values = []
            for col in mapped_cols:
                if col in sub.columns:
                    try:
                        values.append(float(sub[col].astype(float).mean()))
                    except Exception:
                        values.append(0.0)
                else:
                    values.append(0.0)
            rows.append(values)

    M = np.array(rows, dtype=float)
    if normalize and M.size > 0:
        scaler = StandardScaler()
        M = scaler.fit_transform(M)

    result: Dict[str, Dict[str, float]] = {}
    for i, uid in enumerate(user_ids):
        result[str(uid)] = {
            f"beh_{name}": float(M[i, j]) for j, name in enumerate(feature_names)
        }
    return result
