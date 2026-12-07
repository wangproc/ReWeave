# FEMOT front-end preparation

Use the FEMOTR checkpoint and ResNet-18 checkpoint linked in the main README.
The detector exports independent observations, with an empty track-query state
for each image pair.

## Detector

```bash
git clone https://github.com/Event-AHU/FEMOT.git third_party/FEMOT
```

Set `FEMOTR_ROOT` to the upstream directory containing `models/`, `data/` and
`structures/`. The reference snapshot uses `FEMOT/FEMOT`.
Build its deformable-attention extension according to the upstream installation
instructions. For Python 3.9, apply the compatibility patches in `tools/patches/`
to the corresponding upstream paths.

```bash
git -C third_party/FEMOT apply ../../tools/patches/femot_offline_backbone.patch
git -C third_party/FEMOT apply ../../tools/patches/femot_py39_annotations.patch
git -C third_party/FEMOT apply ../../tools/patches/femot_py39_annotations_extra.patch
```

```bash
python tools/export_detections.py \
  --official-root "$FEMOTR_ROOT" --config configs/femotr.yaml \
  --checkpoint /path/to/checkpoint_12.pth \
  --data-split datasets/FEMOT/test \
  --output-dir outputs/detections/test \
  --feature-output-dir outputs/queries/test \
  --score-threshold 0.01 --device cuda
```

## Regional features

For each sequence, extract frame and event regional descriptors using the same
boxes. RoIAlign pools the shared frozen ResNet-18 trunk at stride 8.

```bash
python tools/export_roi_features.py \
  --sequence datasets/FEMOT/test/<sequence> \
  --detections outputs/detections/test/<sequence>.txt \
  --weights /path/to/resnet18-5c106cde.pth \
  --output outputs/roi/test/<sequence>.npz --device cuda
```

## Observation bank

Apply the supplied observation calibration and query projection weights:

```bash
python tools/prepare_observation_bank.py \
  --dataset-split datasets/FEMOT/test \
  --detections outputs/detections/test \
  --query-features outputs/queries/test \
  --roi-features outputs/roi/test \
  --sequences-file configs/test20.txt \
  --output outputs/prepared/bank/test20
```

Place the bank at `bank/test20/` under the chosen input root. Copy its sequence
metadata into the `test20` entry of `metadata.json`. The input root uses:

```text
<input-root>/
|-- bank/test20/<sequence>.npz
|-- event_support/test20/<sequence>.npz
`-- metadata.json
```

`run.py` validates the cached event queries against the reconstructed tracklet
graph. For newly exported observations, pass `--events-dir` to recompute the
queries from the aligned raw events.

## Training the front-end adapters

Prepare training descriptors by running the detector and regional feature
exporters on `datasets/FEMOT/train`.

Build calibration supervision on the specified sequences:

```bash
python tools/prepare_calibration_dataset.py \
  --dataset-split datasets/FEMOT/train \
  --detections outputs/detections/train \
  --query-features outputs/queries/train \
  --roi-features outputs/roi/train \
  --sequences-file configs/train19.txt \
  --output outputs/calibration_train.npz
```

Repeat with `configs/validation6.txt` to create
`outputs/calibration_validation.npz`, then train:

```bash
python tools/train_observation_calibration.py \
  --train-dataset outputs/calibration_train.npz \
  --validation-dataset outputs/calibration_validation.npz \
  --output outputs/observation_calibration.pt --epochs 30 --device cuda
```

Build query-identity observations with `tools/prepare_identity_observations.py`.
Use `outputs/queries/train` as `--features`, and use `configs/train60.txt` and
`configs/train10_holdout.txt` as the two sequence lists.

```bash
python tools/prepare_identity_observations.py \
  --dataset-split datasets/FEMOT/train \
  --detections outputs/detections/train \
  --features outputs/queries/train \
  --sequences-file configs/train60.txt \
  --output outputs/query_train.npz

python tools/prepare_identity_observations.py \
  --dataset-split datasets/FEMOT/train \
  --detections outputs/detections/train \
  --features outputs/queries/train \
  --sequences-file configs/train10_holdout.txt \
  --output outputs/query_validation.npz

python tools/train_query_projection.py \
  --train-dataset outputs/query_train.npz \
  --validation-dataset outputs/query_validation.npz \
  --embedding-dim 96 --epochs 50 \
  --output outputs/query_projection.pt --device cuda
```

The same identity-observation preparation tool can use the regional feature
folder as `--features` with `configs/train25.txt` to regenerate the MCIM training
observations.
