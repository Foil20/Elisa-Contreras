# AI-Generated Image Detection on CIFAKE (CECS 456)

Binary classifier: REAL photo vs. AI-generated (FAKE) image. Two models are
trained on identical splits and compared:

| Model | Input | Notes |
|---|---|---|
| `cnn` | 32x32 | Small custom CNN (3x Conv-BN-ReLU-MaxPool, Dropout, Linear) trained from scratch |
| `resnet18` | 64x64 | ImageNet-pretrained ResNet18, last layer replaced, fully fine-tuned |

Robustness is tested (no retraining) on blurred (Gaussian, radius 1), noisy
(Gaussian, std 0.1) and JPEG-compressed (quality 30) copies of the test set.
FAKE is the positive class for F1 and ROC-AUC.

## 1. Install
```bash
git clone <this repo> && cd cifake-detector
pip install -r requirements.txt
```

## 2. Get the data
Dataset: CIFAKE (Bird & Lotfi) on Kaggle,
`birdy654/cifake-real-and-ai-generated-synthetic-images`.
```bash
python download_data.py          # needs a Kaggle account / API token
```
Expected layout: `data/cifake/train/{REAL,FAKE}` and `data/cifake/test/{REAL,FAKE}`.
If the symlink fails, pass `--data-dir <printed path>` to the scripts below.
Validation = 10% of the train folder (fixed seed 42). The test folder is only
used in `evaluate.py`.

## 3. Train
```bash
python train.py --model cnn --epochs 10
python train.py --model resnet18 --epochs 4
```
Quick smoke test first: `python train.py --model cnn --epochs 1 --train-subset 2000`.
Best checkpoint (lowest val loss), history JSON and learning curves go to `checkpoints/`.

## 4. Evaluate
```bash
python evaluate.py --models cnn resnet18
```
Outputs in `results/`: `results.csv`, `results.md` (F1 / ROC-AUC table by condition),
`*_confusion.png`, `*_examples.png` (correct and wrong predictions).

## Reproducibility
Seed 42 everywhere. Hardware/runtime: fill in after your run.

## Individual contribution
Fill in: who wrote which file/experiment (for a solo project, state that all code
and experiments were done by you).

## Citations
- CIFAKE: Bird & Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images", 2023.
- ResNet: He et al., "Deep Residual Learning for Image Recognition", CVPR 2016.
- PyTorch / torchvision, scikit-learn.
