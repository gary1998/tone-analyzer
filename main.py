import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from preprocess.text import clean_texts_grouped_by_user
from features.tone.vader import compute_vader_tone
from features.tone.ibm_watson import compute_ibm_tone_if_configured
from features.semantic.embedding import encode_user_corpus
from features.behavioral.encoder import encode_behavioral_features
from clustering.umap_cluster import reduce_and_cluster
from visualize.plots import save_umap_scatter


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_output_dir(output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def group_corpus(df: pd.DataFrame) -> Dict[str, List[str]]:
    by_user: Dict[str, List[str]] = {}
    for user_id, group in df.groupby("user_id"):
        texts = [t for t in group["text"].astype(str).tolist() if t and t.strip()]
        by_user[str(user_id)] = texts
    return by_user


def build_feature_matrix(
    user_to_texts: Dict[str, List[str]],
    df_raw: pd.DataFrame,
    config: Dict,
) -> pd.DataFrame:
    user_ids: List[str] = list(user_to_texts.keys())

    # Text preprocessing
    cleaned_texts_by_user = clean_texts_grouped_by_user(user_to_texts, config["preprocess"])  # type: ignore

    # Tone features
    tone_vader = compute_vader_tone(cleaned_texts_by_user) if config["features"]["tone"].get("use_vader", True) else {}
    tone_ibm = (
        compute_ibm_tone_if_configured(cleaned_texts_by_user)
        if config["features"]["tone"].get("use_ibm_watson", False)
        else {}
    )

    # Semantic embeddings
    semantic_vecs = encode_user_corpus(
        cleaned_texts_by_user,
        model_name=config["features"]["semantic"].get("model_name", "all-MiniLM-L6-v2"),
        normalize_l2=config["features"]["semantic"].get("normalize_l2", True),
    )

    # Behavioral features from tabular columns
    behavioral_vecs = encode_behavioral_features(
        df_raw,
        user_ids,
        columns_config=config["features"]["behavioral"].get("columns", {}),
        normalize=config["features"]["behavioral"].get("normalize", True),
    )

    # Align all into a single DataFrame
    frames: List[pd.DataFrame] = []

    if semantic_vecs:
        frames.append(pd.DataFrame.from_dict(semantic_vecs, orient="index"))
    if behavioral_vecs:
        frames.append(pd.DataFrame.from_dict(behavioral_vecs, orient="index"))
    if tone_vader:
        frames.append(pd.DataFrame.from_dict(tone_vader, orient="index"))
    if tone_ibm:
        frames.append(pd.DataFrame.from_dict(tone_ibm, orient="index"))

    if not frames:
        raise ValueError("No features produced. Check inputs and configuration.")

    X = pd.concat(frames, axis=1).fillna(0.0)
    X.index.name = "user_id"
    return X


def main():
    parser = argparse.ArgumentParser(description="Ideological Segmentation Pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV with columns: user_id, platform, text, ...")
    parser.add_argument("--output-dir", required=True, help="Directory to store outputs")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    args = parser.parse_args()

    config = load_config(args.config)
    np.random.seed(config.get("seed", 42))

    output_dir = ensure_output_dir(args.output_dir)

    df = pd.read_csv(args.input)
    required_cols = {"user_id", "text"}
    if not required_cols.issubset(set(c.lower() for c in df.columns)):
        # Try to normalize column names
        df.columns = [c.lower() for c in df.columns]
        if not required_cols.issubset(set(df.columns)):
            raise ValueError("Input CSV must include columns: user_id, text")

    user_to_texts = group_corpus(df)

    # Build feature matrix
    feature_df = build_feature_matrix(user_to_texts, df, config)

    # UMAP + clustering
    umap_config = config.get("umap", {})
    cluster_config = config.get("cluster", {})

    embedding_2d, labels = reduce_and_cluster(
        feature_df.values.astype(float),
        umap_params=umap_config,
        cluster_params=cluster_config,
    )

    # Save outputs
    out_df = pd.DataFrame(
        {
            "user_id": feature_df.index.tolist(),
            "umap_x": embedding_2d[:, 0],
            "umap_y": embedding_2d[:, 1],
            "cluster": labels,
        }
    )
    out_csv = output_dir / "clusters.csv"
    out_df.to_csv(out_csv, index=False)

    # Plot
    plot_path = output_dir / "umap.png"
    save_umap_scatter(out_df, str(plot_path))

    print(f"Saved: {out_csv}")
    print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()
