<div align="center">

# ReWeave

### Remember and Revise: Multi-Object Tracking Using Frames and Events

**Remember identity. Revise connections.**

<p>
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white" alt="Python 3.9">
  <img src="https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1.2">
  <img src="https://img.shields.io/badge/Tracking-Frames%20%2B%20Events-7155A5" alt="Frame-event multi-object tracking">
</p>

<p>
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#data-preparation">Data Preparation</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#tracking-and-evaluation">Tracking &amp; Evaluation</a>
</p>

</div>

<p align="center">
  <img src="assets/framework.png" width="98%" alt="ReWeave framework: memory-conditioned identity matching and event-supported identity revision">
</p>

<p align="center"><em>Frame–event history supports identity matching; event motion supports trajectory revision.</em></p>

<a id="method"></a>

## ✨ Method

ReWeave uses frame–event history to match identities and event motion to revise
trajectory connections.

- **MCIM** matches candidates against recent frame–event history.
- **EIR** combines event motion, appearance, and geometry to revise tracklet links.

<a id="results"></a>

## 📊 Results

Final ReWeave results reported in the manuscript:

| Dataset | HOTA ↑ | DetA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FEMOT** | **50.3** | 48.2 | 53.8 | 54.3 | **64.2** |
| **DSEC-ID** | **59.4** | 54.3 | 65.4 | 59.9 | **69.4** |

See the supplementary material for dataset protocols, implementation settings,
and additional experiments.

<a id="installation"></a>

## 🛠️ Installation

Run all commands from the repository root. The reference environment uses
Python 3.9, PyTorch 2.1.2, NumPy 1.26.3, SciPy 1.13.1, and scikit-learn 1.5.2.

```bash
conda env create -f environment.yml
conda activate reweave
```

<details>
<summary><b>CPU environment for training and tracking with the prepared inputs</b></summary>

```bash
conda create -n reweave python=3.9 -y
conda activate reweave
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

</details>

<a id="data-preparation"></a>

## 📦 Data Preparation

### 1. Download the prepared inputs

Download **[FEMOT prepared inputs · 225.8 MB](https://drive.google.com/file/d/1az4ZG-cH9v_jAwa3zqfeCYM9uAgGK3gw/view?usp=drive_link)**.
The archive contains aligned observations, training descriptors, preliminary
training tracks, and event-support queries.

Extract the archive from the repository root, then verify the input files:

```bash
python -m zipfile -e /path/to/ReWeave_FEMOT_Prepared_Inputs.zip .
python verify.py --inputs data/femot
```

The extracted directory is organized as follows:

```text
data/femot/
├── bank/
├── event_support/
├── training_tracks/
├── training_observations.npz
├── training_observations.json
└── metadata.json
```

### 2. Prepare the FEMOT annotations

Download FEMOT from the authors' [dataset page](https://github.com/Event-AHU/FEMOT#dvd-femot-dataset)
([image version](https://pan.baidu.com/s/1subwHuu9sOOC2rjtufPJbw?pwd=AHUE)).
Place the dataset at `datasets/FEMOT/`. Training reads the training-side identity
annotations; metric computation reads the test annotations.

```text
datasets/FEMOT/
├── train/
│   └── <sequence>/
│       ├── gt/gt.txt
│       └── seqinfo.ini
└── test/
    └── <sequence>/
        ├── gt/gt.txt
        └── seqinfo.ini
```

The sequence lists are fixed in `configs/train19.txt`,
`configs/validation6.txt`, and `configs/test20.txt`:

| Fitting | Internal validation | Test |
| :---: | :---: | :---: |
| 19 sequences | 6 sequences | 20 sequences |

<a id="training"></a>

## 🚀 Training

Train MCIM and EIR in the following order. Both commands write their trained
models into `checkpoints/`, the default model directory used by `run.py`.

### Step 1 · Train MCIM

Train the identity scorer from the prepared frame–event observations:

```bash
python train.py --stage mcim \
  --inputs data/femot \
  --output checkpoints
```

This produces **`checkpoints/mcim.pt`**. MCIM uses AdamW for 12 epochs with a
batch size of 512, a learning rate of 0.001, and weight decay of 0.001. The
checkpoint is selected by ROC-AUC on the six validation sequences.

### Step 2 · Train EIR

Train the event-supported connection scorer using the prepared tracklet pairs
and FEMOT training annotations:

```bash
python train.py --stage eir \
  --inputs data/femot \
  --dataset-root datasets/FEMOT \
  --output checkpoints
```

This produces **`checkpoints/eir.joblib`**. EIR uses 24 tracklet-pair features
and 16 event-support features. The gradient-boosted classifier uses 160
iterations, 31 maximum leaves, and a learning rate of 0.08. Competing links
receive increased training weight.

Training settings are summarized in [`configs/training.json`](configs/training.json).
If FEMOT is stored elsewhere, set `--dataset-root` to its location.

<a id="tracking-and-evaluation"></a>

## ▶️ Tracking and Evaluation

### Run tracking

After completing the two training stages, run the full tracking pipeline:

```bash
python run.py --inputs data/femot --checkpoints checkpoints --output outputs/femot
```

The pipeline performs memory-conditioned association, track-quality filtering,
coarse linking, and event-supported tracklet reassociation. It writes one MOT
result file per test sequence; intermediate tracks are saved under
`outputs/femot/intermediate/`.

Event-support queries are tied to the candidate tracklet graph. If retraining
changes this graph, supply frame-aligned raw events to recompute the support:

```bash
python run.py --inputs data/femot --checkpoints checkpoints \
  --events-dir /path/to/frame_aligned_events \
  --output outputs/femot
```

Raw-event downloads and the slicing tool are linked under
[Input Preparation](#input-preparation).

### Evaluate on FEMOT

Install the reference TrackEval revision:

```bash
git clone https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval
git -C third_party/TrackEval checkout d5208f5629b11916315131dcd332dc492335f6a5
```

Compute HOTA, CLEAR, and Identity metrics with the combined pedestrian/car
protocol:

```bash
python evaluate.py \
  --dataset-root datasets/FEMOT \
  --predictions outputs/femot \
  --trackeval-root third_party/TrackEval \
  --output outputs/evaluation
```

The metric summary is written to `outputs/evaluation/metrics.json`.
Reference predictions and their full-precision summary are provided in
[`results/femot/`](results/femot/) and
[`results/femot_metrics.json`](results/femot_metrics.json).

<details>
<summary><b>Compare prediction files with the supplied reference</b></summary>

```bash
python verify.py --predictions outputs/femot
```

This checks whether all 20 sequence files exactly match the supplied reference.

</details>

<a id="input-preparation"></a>

## 🔧 Input Preparation

<details>
<summary><b>Prepare front-end observations and aligned event inputs</b></summary>

Follow [the front-end instructions](docs/front_end.md) to export independent
FEMOTR detections and regional descriptors. The detector is held fixed during
association training.

| Resource | Download |
| :--- | :--- |
| FEMOTR detector | [Official checkpoint](https://pan.baidu.com/s/1Mr9kE0Qr5L-PUcxNgZ51WQ?pwd=AHUE) |
| ResNet-18 regional backbone | [PyTorch checkpoint](https://download.pytorch.org/models/resnet18-5c106cde.pth) |
| Raw FEMOT events | [Official event recordings](https://pan.baidu.com/s/10fp6SazphDQl6omdiAkvRQ?pwd=xm43) |

Frame-aligned event slices store `x`, `y`, `t`, `p`, `t0`, and `t1` in
`<sequence>/<frame:06d>.npz`. To recompute event support for regenerated
observations, provide their root:

```bash
python run.py --events-dir /path/to/frame_aligned_events --output outputs/femot_events
```

`tools/slice_events.py` converts raw recordings using the selected APS stride
and offset. The event branch accumulates three count images per interval,
estimates DIS displacement fields, and queries candidate boxes in both directions.

</details>

<details>
<summary><b>DSEC data import</b></summary>

DSEC image/event readers, annotation import, and dataset metadata are provided
in `tools/dsec_io.py`, `tools/import_dsec_data.py`, and `configs/dsec/`.
See [the data import instructions](docs/dsec.md).

</details>

## 📁 Repository Layout

```text
ReWeave/
├── train.py                    # MCIM and EIR training
├── run.py                      # Full tracking pipeline
├── evaluate.py                 # FEMOT metric computation
├── verify.py                   # File and prediction verification
├── reweave/                    # Tracking modules
├── configs/                    # Sequence lists and settings
├── checkpoints/                # Model files
├── data/femot/                 # Downloaded prepared inputs
├── results/                    # Reference predictions and metrics
├── tools/                      # Input preparation and evaluation
└── assets/                     # Framework illustration
```

## 🤝 Acknowledgements

We thank the authors of [FEMOT](https://github.com/Event-AHU/FEMOT),
[DSEC-Detection](https://github.com/uzh-rpg/dsec-det), and
[TrackEval](https://github.com/JonathonLuiten/TrackEval) for making their data
and code available. Event displacement uses OpenCV DIS. Graph assignment uses
SciPy's sparse bipartite matching solver.
