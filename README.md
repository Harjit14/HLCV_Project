# Detecting Inpainted Images

**HLCV research project · TGIF dataset · PyTorch**

How well can a detector tell an original image from an inpainted one? This project compares an image-level ResNet-18 baseline with patch-aware Vision Transformers and tests how detection changes across generators, manipulation types, and image corruptions.

[Results](#baseline-results) · [Patch-level visualization](#patch-level-visualization) · [Quick start](#quick-start) · [Repository guide](#repository-guide)

## Baseline results

Each ResNet-18 run was trained and evaluated on separate splits of its TGIF subset using seed 42. The table reports the saved test metrics.

| TGIF subset | Manipulation | Accuracy | F1 | AUROC |
| --- | --- | ---: | ---: | ---: |
| [`ps-sp`](outputs/baseline/resnet18_ps-sp_seed42/testMetrics.json) | Spliced | 54.66% | 0.537 | 0.552 |
| [`sd2-sp`](outputs/baseline/resnet18_sd2-sp_seed42/testMetrics.json) | Spliced | 54.81% | 0.526 | 0.572 |
| [`sd2-fr`](outputs/baseline/resnet18_sd2-fr_seed42/testMetrics.json) | Fully regenerated | 75.80% | 0.752 | 0.829 |
| [`sdxl-fr`](outputs/baseline/resnet18_sdxl-fr_seed42/testMetrics.json) | Fully regenerated | 85.28% | 0.830 | 0.979 |

Both spliced subsets scored below 0.58 AUROC in these runs, while both fully regenerated subsets exceeded 0.82. The [cross-generator results](outputs/baseline/resnet18_ps-sp_seed42/cross_generator) show how the `ps-sp` checkpoint transfers to the other subsets. The [robustness summary](outputs/baseline/resnet18_ps-sp_seed42/robustnessSummary.csv) compares performance under image corruptions such as JPEG compression and blur.

## Patch-level visualization

The patch-aware detector uses DINO or MAE Vision Transformer backbones to predict an image-level label and produce a spatial score map. The experiment outputs include frozen and partially fine-tuned backbone runs. Saved validation heatmaps show where the detector assigned high patch scores, including examples it misclassified.

[Browse example heatmaps from the frozen DINO run on `ps-sp`](outputs/local_detector/ps-sp/dino_patchaware_ps_224_frozen_seed42/validation_evaluation/heatmaps)

## Quick start

### Set up Python and download the artifacts

Run these commands from a terminal with Python, Git, and Git LFS installed. The saved artifacts are tracked with Git LFS. Run `git lfs pull` if files under `outputs/` were left as pointers after cloning.

```bash
git lfs install
git clone https://github.com/Harjit14/HLCV_Project.git
cd HLCV_Project
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies.

```bash
python -m pip install torch torchvision pillow timm numpy scikit-learn pandas matplotlib
```

### Prepare the data

Use your own copy of TGIF. Within the dataset root, keep the `orig/`, `masks/`, and manipulation folders with their original filenames and split structure. For the commands below, you need `ps-sp/`. The saved baseline experiments also use `sd2-sp/`, `sd2-fr/`, and `sdxl-fr/`.

Replace `/path/to/tgif` with your dataset path. The first command checks source and mask metadata, checks for cross-split leakage, and loads one batch from each split.

```bash
python projectstarter.py --root "/path/to/tgif" --fakeFolder ps-sp --workers 0
```

### Train and evaluate ResNet-18

Train into a separate directory so you can keep the checked-in run for comparison.

```bash
python -m src.baseline.train --root "/path/to/tgif" --fakeFolder ps-sp --workers 0 --outputDir runs/resnet18_ps-sp
python -m src.baseline.evaluate --root "/path/to/tgif" --checkpoint runs/resnet18_ps-sp/bestModel.pth --workers 0
```

For the patch-aware detector, run `python -m src.local_detector.train --help` for the backbone and training options, and `python -m src.local_detector.evaluate --help` for checkpoint evaluation and heatmap export.

## Repository guide

| Path | What you will find |
| --- | --- |
| [`projectstarter.py`](projectstarter.py) | TGIF sample discovery, source and mask matching, split validation, and a DataLoader smoke test |
| [`src/baseline/`](src/baseline) | ResNet-18 training, cross-generator evaluation, corruption tests, and analysis by mask ratio and difficulty |
| [`src/local_detector/`](src/local_detector) | Patch-aware ViT training, validation, heatmap export, and robustness evaluation |
| [`outputs/baseline/`](outputs/baseline) | Baseline checkpoints, test metrics, predictions, and robustness reports |
| [`outputs/local_detector/`](outputs/local_detector) | Patch-aware checkpoints, run configurations, validation metrics, and heatmaps |
