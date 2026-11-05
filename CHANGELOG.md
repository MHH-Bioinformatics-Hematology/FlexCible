# Changelog

## 0.1.0 (2026-11-05)

First release. FlexCible predicts the Hi-C contact map of a cell from its chromatin marks and a consensus map of other cell types. It accompanies the manuscript "FlexCible: flexible-input prediction of chromatin architecture from chromatin marks and a consensus matrix" (J. Wolff, submitted).

### What is in this release

- The `flexcible` package and command line: `predict`, `precompute`, `train`, `train_multires`, `evaluate`, `loops`, `diagnose` and `plot`.
- Prediction from any subset of the 13 marks (CTCF, RAD21, SMC3 and ten histone modifications), with or without DNA methylation, with or without a consensus map, at 25, 10, 5 or 2 kb, from one trained model.
- Prediction of new cells from bigWig tracks only (`--bigwig-dir`, `--cell`), with missing marks declared by `--absent-track` and other signal scales fitted by `--renormalize-tracks`.
- Output as cool files with log observed/expected values within 2 Mb of the diagonal, readable by HiGlass, HiCExplorer and cooltools.
- Scripts for preparing targets (`scripts/oe_proper.py`), consensus maps (`scripts/consensus_loo.py`) and for every analysis of the manuscript.
- A toy quickstart (`examples/quickstart/run.sh`) that runs the complete pipeline on a synthetic genome in a few minutes on a CPU.
- Documentation at https://flexcible.readthedocs.io: installation, quickstart, tutorial, released model, configuration reference, command line and troubleshooting.

### Released model and data

The trained model, the consensus maps, the split files, the benchmark models and all result tables are deposited on Zenodo, https://doi.org/10.5281/zenodo.23922797. The README and the released-model page describe how to predict a cell with `flexcible_released_model.zip` and `consensus12_maps.zip`.

### Requirements

Python 3.10 or newer, PyTorch, cooler, pyBigWig, pyfaidx, numpy, scipy, pyyaml, tqdm and matplotlib. A graphics card is optional; a chromosome takes seconds on a GPU and about a minute on eight CPU threads.

### Licence

MIT.
