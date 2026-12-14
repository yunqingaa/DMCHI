"""Run FC-KMeans, Sequence K-medoids, DEC and Entropic Clustering."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from external_baselines import main

if __name__ == "__main__":
    main()
