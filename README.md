# Neuronal cell segmentation in fluorescence microscopy

A model comparison on the Fluorescent Neuronal Cells v2 (FNC v2) dataset: four supervised segmentation
architectures trained on the project data, compared with a zero-shot cell foundation model (Cellpose-SAM).

**Status:** work in progress. Model selection has not been finalised and the held-out test set has not been used.

## Aim

To identify which deep-learning segmentation model best segments and counts neuronal cells in the FNC v2
images, and to judge how much fine-tuning could improve it.

## Dataset

FNC v2 (Clissa et al., *Scientific Data* 11:184, 2024; DOI 10.1038/s41597-024-03005-9; data DOI
10.6092/unibo/amsacta/7347; CC BY 4.0). 2D epifluorescence images of rodent brain slices: 1874 images, of which
750 have expert masks. The unlabelled images are not used. One green training image (#128) is missing from the
archive used here, so 749 image–mask pairs are usable. The dataset is not included in this repository.

| Collection | Stained structure | Animals, microscope | Labelled images |
|---|---|---|---|
| Green | Nucleus (cFOS) | Mouse, 200× | 283 |
| Yellow | Cytoplasm (CTb tracer) | Mouse, 200× | 283 |
| Red | Cytoplasm (orexin, TPH, TH) | Mouse (200×) and rat (250×) | 184 |

The colour is the filter used for imaging, not a cell type. Green and yellow show the same tissue sections stained
twice. Foreground is only 0.6–2.6% of the pixels. All three collections are combined into one training pool, and
results are reported overall and per collection.

## Evaluation design

- **Test:** the official test split (186 images), untouched until the final model is chosen.
- **Train / validation:** the remaining 563 images, split **by animal** (about 20% of the animals held out) so that
  images of the same animal never appear on both sides. Two splits are used (seeds 42 and 43):
  Split 1 has 478 train and 85 validation images, Split 2 has 415 train and 148 validation images.
- **Complete-image evaluation:** predictions are made on whole images (256 px tiles, 64 px overlap, blended) and
  compared with the original masks. Crop-based validation during training is only a training monitor.
- **Metrics:** pixel level (Dice, IoU, precision, recall, accuracy, specificity); object level (F1 at IoU ≥ 0.5, with
  objects defined as connected blobs of the mask) and counting error (MAE).
- **Selection rule (metrics only):** pooled Dice (a difference under 0.02 is a tie), then object-level F1, then
  counting MAE, averaged over the two splits. Cost is reported but not used. The selected model is evaluated once
  on the test set.

## Models

| Model | Pretraining | Use |
|---|---|---|
| U-Net, U-Net++, FPN, DeepLabV3+ | ResNet34 encoder, ImageNet | Trained on FNC, identical recipe |
| Cellpose-SAM (`cpsam`) | Large cell-segmentation datasets | Zero-shot, no training on FNC |

Training recipe: 256 × 256 crops (70% centred on cells), flips, rotations, brightness/contrast and noise
augmentation, BCE + Dice loss, AdamW (learning rate 1e-4), batch size 4, mixed precision, up to 50 epochs with
early stopping after 10.

## Repository structure

```
configs/base.yaml          training settings (one run)
configs/experiments.yaml   experiment queue (folds and models)
scripts/make_manifest.py   builds data/manifest.csv and the two animal-grouped splits
scripts/train.py           trains one model (resumable)
scripts/run_queue.py       runs the models one after another, with retry and resume
scripts/evaluate_full.py   full-image tiled evaluation
scripts/compare_eval.py    comparison table of validation results
scripts/run_cellpose.py    Cellpose-SAM zero-shot predictions
scripts/score_predictions.py   scores saved predictions with the same metrics
```

## Setup

Tested with Python 3.10, PyTorch 2.14.1 (CUDA 13.0) on a laptop with an RTX 3050 (6 GB) and 16 GB RAM.

```
conda create -n neuroseg python=3.10 -y
conda activate neuroseg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Download FNC v2, unpack the collections to `data/dataset_v2/{green,yellow,red}` and save the dataset's
`metadata_v2.xlsx` as `data/metadata_v2.xlsx`. Run every command from the repository root.

## Usage

```
python scripts\make_manifest.py                      # builds data/manifest.csv (check the printed counts)

python scripts\run_queue.py --dry-run                # shows what will run
python scripts\run_queue.py                          # Split 1: U-Net, FPN, DeepLabV3+, U-Net++
python scripts\run_queue.py --folds role_2           # Split 2

for /d %d in (results\runs\*_role_1_*) do python scripts\evaluate_full.py --run-dir %d --split val
for /d %d in (results\runs\*_role_2_*) do python scripts\evaluate_full.py --run-dir %d --split val

python scripts\run_cellpose.py                       # Cellpose-SAM zero-shot on the validation images
python scripts\score_predictions.py --pred-dir results\cellpose_cpsam --split-col role_1 --name cpsam_zeroshot_role_1 --label "Cellpose-SAM cpsam (zero-shot)"
python scripts\score_predictions.py --pred-dir results\cellpose_cpsam --split-col role_2 --name cpsam_zeroshot_role_2 --label "Cellpose-SAM cpsam (zero-shot)"

python scripts\compare_eval.py                       # validation comparison table
```

The test set is evaluated only for the final selected model:

```
python scripts\evaluate_full.py --run-dir results\runs\<selected-run> --split test --final
```

An interrupted training run resumes when the same command is run again. Optionally, keep the Cellpose weights
outside the user folder with `set CELLPOSE_LOCAL_MODELS_PATH=<folder>` before running `run_cellpose.py`.

## Results so far

Complete validation images, probability threshold 0.5, mean of the two splits. The test set has not been used.

| Model | Dice | Object F1 | Count MAE |
|---|---|---|---|
| FPN | 0.7215 | 0.689 | 4.14 |
| U-Net++ | 0.7116 | 0.682 | 4.44 |
| U-Net | 0.7078 | 0.679 | 4.64 |
| DeepLabV3+ | 0.6971 | 0.642 | 5.08 |
| Cellpose-SAM (zero-shot) | 0.3426 | 0.446 | 13.51 |

- FPN ranks first on both splits and on all three criteria, but its Dice margin over U-Net++ and U-Net is inside
  the 0.02 tie width, so no final selection has been made.
- Crop-based validation overstated performance by about 0.1 Dice. The loss is in precision: the models find the
  cells but also label extra foreground. Threshold tuning adds at most 0.02 Dice.
- Zero-shot Cellpose-SAM is far behind. Full fine-tuning (304.6 M parameters, AdamW in 32-bit precision) needs
  about 4.5 GiB before activations, so it very likely does not fit on a 6 GB GPU.

## Limitations

- 172 of the 186 test images come from animals that also appear in the train/validation pool (a property of the
  official split), so test scores may be optimistic compared with unseen animals.
- Two splits with one run per model; validation Dice varies by about ±0.03 between epochs, so differences below
  about 0.02 are treated as ties. The red validation sets are small (15 and 31 images).
- The causes of the false positives (unlabelled or ambiguous cells, outline over-spill, artifacts) are hypotheses
  and have not yet been tested. Cellpose-SAM was run with default settings only.

## Citation

If you use the data, please cite Clissa et al., *Scientific Data* 11:184 (2024) and the FNC v2 dataset record
(DOI 10.6092/unibo/amsacta/7347).

## Licence

Add the licence of your choice. Note that the dataset is CC BY 4.0, and check the licences of Cellpose and the
other dependencies before redistributing.
