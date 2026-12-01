# Pharmaceutical Drugs & Vitamins Classification

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

Image classification of 10 classes of drugs and vitamins with transfer learning. The project went through three steps:
a weak VGG16 baseline, an improved ResNet50 model, and a GPU-optimized version with fine-tuning.

Dataset: [Pharmaceutical Drugs and Vitamins – Synthetic Images (Kaggle)](https://www.kaggle.com/datasets/vencerlanz09/pharmaceutical-drugs-and-vitamins-synthetic-images)
(10,000 images, 10 classes, 80/20 train/test split)

![Dataset samples](dataset_samples.png)

## Results

| Step | Model | Result |
|---|---|---|
| 1. Baseline | VGG16, frozen layers, no augmentation | 60.2% validation accuracy |
| 2. Improved | ResNet50, data augmentation, mixed precision, EarlyStopping + ReduceLROnPlateau | 86.6% validation accuracy |
| 3. Fine-tuning | Step 2 + top ResNet50 layers unfrozen, low learning rate | **89.9% test accuracy**, macro F1 0.90 |

During fine-tuning validation accuracy went up to ~99%, but test accuracy stayed around 90%. So fine-tuning mostly
fit the training distribution better; the frozen model in step 2 had already learned most of what generalizes.

Baseline (step 1):

![Baseline](first_version.png)

Improved model (step 2):

![Improved model](final_version.png)

## What changed between steps

**Step 1 → 2** (`transfer_learning.py`)
- VGG16 replaced with ResNet50 (ImageNet weights), Global Average Pooling + Dense(256) + Dropout head
- Augmentation: rotation, shift, shear, zoom, horizontal flip
- `mixed_float16` for faster training and less VRAM
- EarlyStopping and ReduceLROnPlateau

**Step 2 → 3** (`gpu_finetuning.py`)
- GPU check and memory growth (prevents out-of-memory errors), batch size 64
- Checkpointing and saved training history, so a stopped run can continue
- Optional fine-tuning phase: top layers of ResNet50 unfrozen with a lower learning rate
- Classification report, confusion matrix and sample predictions

## Running

Download the dataset from Kaggle and extract it into a folder named `Dataset/` next to the scripts.

```bash
pip install -r requirements.txt
python transfer_learning.py    # step 2
python gpu_finetuning.py       # step 3 (runs on CPU too, but very slowly; asks whether to fine-tune)
```

The GPU version was originally a separate repo (`gpu-accelerated-transfer-learning`) and was merged here with its history.
