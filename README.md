# Tone Analyzer / Ideological Segmentation Pipeline

A modular pipeline that fuses tone signals, semantic embeddings, and behavioral features from social media activity to discover ideological clusters using UMAP + clustering.

## Quick start

1) Create and activate a Python 3.10+ environment, then install dependencies:

```bash
pip install -r requirements.txt
```

2) Prepare input data as a CSV (example schema):

- user_id (str)
- platform (str; e.g., twitter, linkedin)
- text (str; a single post or concatenated posts)
- Optional behavioral columns (numeric): likes_count, follows_known, engagement_entropy

3) Run the pipeline:

```bash
python main.py \
  --input data/sample_input.csv \
  --output-dir data/processed \
  --config config.yaml
```

Outputs:
- clusters.csv: per-user cluster assignments and UMAP coordinates
- umap.png: 2D scatter plot of clusters

## Configuration
See config.yaml for model and clustering settings. IBM Tone Analyzer is optional and controlled via environment variables:
- IBM_WATSON_TONE_API_KEY
- IBM_WATSON_TONE_URL

If these are not provided, only VADER tone features are used.

## Directory structure

```
project_root/
├── data/                  # Raw and processed data
├── models/                # External models (if needed)
├── features/              # Tone, semantic, behavioral
├── clustering/            # UMAP + clustering
├── preprocess/            # Text preprocessing utilities
├── visualize/             # Plot generators
├── main.py                # Pipeline orchestrator
├── config.yaml            # Pipeline configuration
├── requirements.txt
├── Dockerfile
└── README.md
```

## Notes
- This scaffold follows the thesis design (tone + semantic + behavioral fusion; UMAP + clustering; visualization and interpretability).
- Replace the input CSV with your collected dataset or wire in API ingestion as needed.
