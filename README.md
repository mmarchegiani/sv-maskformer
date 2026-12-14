# Secondary Vertex Reconstruction with MaskFormers

Machine-learning reconstruction of **secondary vertices** (SV): MaskFormer models (built on [hepattn](https://github.com/mmarchegiani/hepattn))
that cluster the tracks of an event into heavy-flavour decay vertices and regress their properties, trained and
evaluated on CMS simulation. Everything runs through one command, `maskformer`.

This repository reproduces [Secondary vertex reconstruction with MaskFormers](https://arxiv.org/abs/2312.12272) on CMS ttbar simulation:
see [configs/sv/README.md](configs/sv/README.md).

## Setup

The code runs inside a container image with every dependency installed:

```bash
source setup_env.sh        # opens a shell in the image; -v prints the image and commit dates
```

`setup_env.sh` puts this checkout's `src/` first on `PYTHONPATH`, so the code you edit is the code that runs.

Outside the image, in a virtual environment: `pip install -e .` installs the package, its dependencies
(`pyproject.toml`) and the `maskformer` command. Without installing, run `PYTHONPATH=src python -m sv ...`
from the repository root.

## Datasets

The training datasets (the ROOT ntuples and their parquet conversion, split into `train/ val/ test/`) are stored on
the CMU T3, in `root://cmsdata.phys.cmu.edu//store/user/mmarcheg/BTV/sv_reconstruction/training_datasets`.
`fetch_datasets.sh` copies them into the working folder with XRootD (`xrdfs`, `xrdcp`), keeping the folder structure:

```bash
./fetch_datasets.sh                   # everything (14 GB) into ./data/training_datasets
./fetch_datasets.sh --parquet-only    # only the parquet files (1.9 GB): all a training needs
./fetch_datasets.sh /path/to/dir      # into /path/to/dir/training_datasets instead of ./data
```

```
data/training_datasets/
├── TTto4Q_tracks_GenVertex_50k/              fully hadronic ttbar, 50k events
│   ├── TTto4Q_track_*.root                   the ntuples
│   └── parquet/{train,val,test}/*.parquet    their conversion, 80/10/10
├── TTbar_mixed_FH_DL_tracks_GenVertex_50k/   25k fully hadronic + 25k dileptonic events
│   └── parquet/{train,val,test}/*.parquet
├── TTto2L2Nu_tracks_GenVertex_50k/           dileptonic ntuples and their logs
├── TTtoLNu2Q_tracks_GenVertex_50k/           semileptonic ntuples and their logs
└── TTto4Q_tracks_GenVertex/                  a single fully hadronic ntuple
```

A file already downloaded (same size as the remote one) is skipped, so the script can be rerun after an interruption
or when files are added. `data/` is ignored by git.

The `configs/sv/*_falcon.yaml` configs read these local copies (`data/training_datasets/...`, relative to the
repository root); the configs without the suffix read the same datasets on EOS at CERN. With a different download
folder, override `--data.train_path`, `--data.valid_path` and `--data.test_path`.

## Usage

```bash
maskformer --help                # the commands; maskformer <command> --help for the options

# convert the ROOT ntuples to parquet, split into train/ val/ test/
maskformer convert '/path/to/ntuples/*.root' --outdir /path/to/parquet --split 0.8 0.1 0.1

# fit the normalization parameters of the track features and the vertex targets into params/
maskformer norm-par --input /path/to/parquet/train

# train: the config selects the model, the data and the normalization parameters
maskformer train --config configs/sv/gv_tracks.yaml          # data on EOS (lxplus, CERN batch)
maskformer train --config configs/sv/gv_tracks_falcon.yaml   # data downloaded by ./fetch_datasets.sh

# evaluate a run: predictions, losses and the evaluation plots next to its best checkpoint
maskformer evaluate --config logs/<run>/config.yaml --test-path /path/to/parquet/test

# plot a prediction file again (no GPU or torch needed, e.g. in an LCG view)
maskformer plot --input logs/<run>/ckpts/<ckpt>__test_<suffix>.parquet --outdir plots/<run>
```

Any Lightning argument can be appended to `train` and `evaluate`, e.g. `--trainer.max_epochs 5` or `--data.num_workers 0`.

## Where to look next

| | |
|---|---|
| [configs/sv/README.md](configs/sv/README.md) | the problem and its mapping onto the MaskFormer, the model configs and their structure, the full workflow, the evaluation outputs |
| [src/README.md](src/README.md) | the source layout (`maskformer/` general, `sv/` SV-specific), every command and option, checkpoints, job submission on falcon, lxplus and HTCondor |
| [params/README.md](params/README.md) | the normalization parameters of the inputs and targets, and how to refit them |
