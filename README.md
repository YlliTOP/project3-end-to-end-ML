# Salient Object Detection From Scratch

This project implements an end-to-end Salient Object Detection (SOD) pipeline in PyTorch without pre-trained models. It includes dataset preparation, augmentation, a CNN encoder-decoder model, training with checkpoint resume, evaluation metrics, visualizations, and a Streamlit demo.

## Project Structure

```text
.
├── app.py
├── data_loader.py
├── evaluate.py
├── sod_model.py
├── train.py
├── utils.py
├── requirements.txt
├── report.md
└── slides.md
```

## Dataset Layout

Use ECSSD, DUTS, MSRA10K, or another SOD dataset with RGB images and binary masks. Arrange files like this:

```text
data/
└── raw/
    ├── images/
    │   ├── image_001.jpg
    │   └── ...
    └── masks/
        ├── image_001.png
        └── ...
```

Mask filenames should share the same stem as the matching image. For example, `image_001.jpg` matches `image_001.png`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

Inspect the dataset and save a reproducible split manifest:

```bash
python prepare_dataset.py --data-root data/raw
```

```bash
python train.py --data-root data/raw --epochs 20 --image-size 128 --batch-size 16
```

Useful options:

```bash
python train.py --variant baseline
python train.py --variant improved --dropout 0.2 --use-batchnorm
python train.py --resume
```

Checkpoints are saved under `runs/<run-name>/checkpoints/`.

## Evaluate

```bash
python evaluate.py --data-root data/raw --checkpoint runs/baseline/checkpoints/best_model.pt
```

Outputs are written to `runs/<run-name>/evaluation/`.

## Demo

```bash
streamlit run app.py -- --checkpoint runs/baseline/checkpoints/best_model.pt
```

The app lets you upload an image and displays the predicted saliency mask, overlay, and inference time.

## Experiments

Recommended comparison:

| Run | Change | Expected Effect |
| --- | --- | --- |
| Baseline | Plain encoder-decoder | Establish reference performance |
| Improved | BatchNorm + Dropout + stronger augmentation | Better generalization and more stable training |

Fill the final numbers in `report.md` after training and evaluation.
