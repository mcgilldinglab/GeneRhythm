# Installation

## Core Python Package

GeneRhythm requires **Python 3.9–3.11**. We recommend installing into a clean Conda or `venv` environment:

```bash
conda create -n generhythm python=3.11 -y
conda activate generhythm

git clone https://github.com/mcgilldinglab/GeneRhythm.git
cd GeneRhythm
pip install -e .
```

## Optional Extras

Install optional dependencies depending on your analysis modality:

```bash
# Real-time optimal transport trajectories (moscot)
pip install -e ".[realtime]"

# Bulk Cox proportional hazards & Kaplan-Meier validation (lifelines)
pip install -e ".[survival]"

# Documentation & testing tools
pip install -e ".[docs,dev]"
```

## Optional R & Engraving Helpers

- **Pseudotime preprocessing (`generhythm/r/run_monocle_group_nopart.R`, `generhythm/r/trajectory_group.R`)**: Requires R $\ge$ 4.2 with `monocle3` (1.3.1), `Matrix`, `dplyr`, `dynwrap`, and `igraph`.
- **WGCNA comparator & TOM curves (`generhythm/r/wgcna_tom.R`)**: Requires R with `WGCNA`.
- **MusicXML sheet-music engraving (exact manuscript notation)**: Install [MuseScore 4](https://musescore.org/) so `generhythm.sonification.render_musicxml_with_musescore` and `generhythm.plotting.plot_musescore_score` engrave `.musicxml` scores directly:

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y musescore

# macOS (Homebrew)
brew install --cask musescore

# Linux HPC / headless server (AppImage, no root required)
# Download MuseScore-Studio-*.AppImage from https://musescore.org/en/download
chmod +x MuseScore-Studio-*.AppImage
export MUSESCORE_BIN="$PWD/MuseScore-Studio-*.AppImage"
```

## Verify Installation

```bash
python -c "import generhythm; print(generhythm.__version__)"
python scripts/run_task.py --help
```
