# Installation

FlexCible is a Python package (3.10 or later) built on PyTorch. It needs cooler, pyBigWig and pyfaidx to read the input files. A graphics card is used when available; training and prediction also run on the CPU.

## With conda or mamba

```bash
mamba create -n flexcible -c conda-forge -c bioconda python=3.11 pytorch cooler pybigwig pyfaidx numpy scipy pandas h5py pyyaml tqdm matplotlib "pygenometracks>=3.9" hic2cool pytest
mamba activate flexcible
git clone https://github.com/MHH-Bioinformatics-Hematology/FlexCible.git
cd FlexCible
pip install -e .
```

Both channels are needed: pytest, pandas and the dependencies of pygenometracks come from conda-forge, cooler, hic2cool and pygenometracks from bioconda. The command installs everything the tutorial, the quickstart and the test suite use. For a CUDA build of PyTorch follow the selector at pytorch.org and install `torch` first, then the remaining packages.

Tested on Ubuntu 24.04 with Python 3.12, PyTorch 2.12, cooler 0.10.4, pyBigWig 0.3.22, pyfaidx 0.9.0, numpy 1.26, scipy 1.17 and pygenometracks 3.9. A fresh environment installs in about five to ten minutes with mamba, most of it the PyTorch download; `pip install -e .` takes seconds.

## Optional dependencies

| package | used for |
|---|---|
| `hicrep` | the stratum-adjusted correlation coefficient in `flexcible evaluate`; without it, a built-in implementation of the same measure is used |
| `hicexplorer`, `cooltools`, HiGlass | viewing and further analysis of the predicted cool files; not called by FlexCible |

`torch.compile` (PyTorch 2.1 or later) speeds up training; set `train.compile: false` to run without it.

## Check the installation

```bash
flexcible --help
python -m pytest tests -q        # about 30 s on a CPU
```

The test suite builds a tiny synthetic genome and runs the whole pipeline on it; all tests should pass.

## Two ways to call the tool

Every command exists both as a subcommand and as a Python module:

```bash
flexcible predict --config run.yaml --out pred.cool
python -m flexcible.predict --config run.yaml --out pred.cool
```

Multi-GPU training uses the module form with `torchrun` (see the [tutorial](tutorial.md#train)).
