"""Public dataset adapters and standardized AnnData (.h5ad) loaders for GeneRhythm.

Set the environment variable ``GENERHYTHM_DATA`` to your local data root (default: ``./data``).
Run ``python -m datasets.prepare --list`` to view public download sources and build ``.h5ad`` files.
"""
import os
from pathlib import Path

DATA = Path(os.environ.get('GENERHYTHM_DATA', './data'))

PPI = {
    'human': (DATA / 'ppi/hippie_v2_3.txt', DATA / 'ppi/hgnc_complete_set.txt'),
    'mouse': (DATA / 'ppi/mippie_ppi_v1_0.tsv', DATA / 'ppi/mippie_proteins_v1_0.tsv'),
}


def require_file(path: Path, dataset: str) -> Path:
    """Ensure a prepared dataset file exists or raise an actionable download hint."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}\n"
            f"Run `python -m datasets.prepare --dataset {dataset} --download` "
            f"(or set GENERHYTHM_DATA to your prepared data directory)."
        )
    return path
