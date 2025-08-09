import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def save_umap_scatter(df: pd.DataFrame, out_path: str) -> None:
    plt.figure(figsize=(8, 6), dpi=140)
    sns.scatterplot(
        data=df,
        x="umap_x",
        y="umap_y",
        hue="cluster",
        palette="tab10",
        s=18,
        linewidth=0,
        legend="brief",
    )
    plt.title("UMAP projection with cluster labels")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
