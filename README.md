# Music Clustering Project

This repository is organized as a small project for exploring keyword-based music clustering with NumPy, pandas, and Matplotlib.

## Project Structure

- `src/music_clustering_project.py` contains the reusable clustering pipeline.
- `scripts/run_music_clustering.py` is the project entry point.
- `notebooks/music_clustering_project.ipynb` keeps the notebook workflow version.
- `dataset.csv` should be placed in the project root when you want to run the analysis.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python scripts/run_music_clustering.py
```

## Dataset Requirements

The dataset should include these columns:

- `keyword_1`
- `keyword_2`
- `keyword_3`
- `genre`

## What the Project Does

- Loads and validates the dataset
- Combines keyword columns into a single text representation
- Builds Bag of Words and TF-IDF vectors
- Reduces dimensionality with PCA
- Clusters songs with K-Means
- Visualizes the resulting clusters
