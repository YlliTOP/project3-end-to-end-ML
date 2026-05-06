# Salient Object Detection From Scratch

## 1. Background

Salient Object Detection identifies the visually dominant region in an image and produces a pixel-level binary mask. Unlike object detection, the goal is not to classify every object, but to model which region naturally attracts attention.

## 2. Dataset

Dataset used: ECSSD / DUTS / MSRA10K.

Images and masks were paired by filename stem, resized to 128 x 128, normalized to the 0-1 range, and split into 70% training, 15% validation, and 15% testing. Training augmentations included horizontal flip, random crop-resize, and brightness variation.

## 3. Model

The baseline model is a from-scratch CNN encoder-decoder:

- Input: 3 x 128 x 128 RGB image
- Encoder: 4 convolution blocks with ReLU activations and MaxPooling
- Bottleneck: convolution block at the lowest spatial resolution
- Decoder: 4 ConvTranspose2D upsampling blocks
- Output: 1-channel saliency logit map
- Final probability: Sigmoid activation during inference

Loss function:

```text
Binary Cross Entropy + 0.5 * (1 - soft IoU)
```

Optimizer: Adam with learning rate 1e-3.

## 4. Training

Training used a custom PyTorch loop with forward pass, backward pass, optimizer update, validation after every epoch, checkpoint saving, best-model tracking, and early stopping.

Checkpoint resume is supported by saving model weights, optimizer state, best validation loss, epoch, and history after each epoch.

## 5. Evaluation

Metrics:

| Metric | Baseline | Improved |
| --- | ---: | ---: |
| IoU | 0.4096 | 0.4530 |
| Precision | 0.5859 | 0.6495 |
| Recall | 0.5826 | 0.6022 |
| F1 | 0.5808 | 0.6222 |
| MAE | 0.2652 | 0.2300 |
| Inference time/image | 32.20 ms | 47.69 ms |

The improved model performed better than the baseline on all segmentation quality metrics. IoU increased from 0.4096 to 0.4530, and F1-score improved from 0.5808 to 0.6222. Precision also increased, showing that the improved model produced fewer false positive salient regions. MAE decreased from 0.2652 to 0.2300, meaning the predicted masks were closer to the ground-truth masks. The main tradeoff was inference speed: the improved model was slower, increasing from 32.20 ms to 47.69 ms per image.



## 6. Experiments

Experiment 1: Baseline encoder-decoder.

Experiment 2: Improved model with BatchNorm, Dropout, and stronger regularization.

| Experiment | Change | Result |
| --- | --- | --- |
| Baseline | Plain CNN encoder-decoder | IoU = 0.4096, F1 = 0.5808 |
| Improved | BatchNorm + Dropout | IoU = 0.4530, F1 = 0.6222 |


## 7. Visual Results

Sample visualizations were generated in:

- `runs/baseline/evaluation/`
- `runs/improved/evaluation/`

Each visualization contains the input image, ground-truth mask, predicted saliency mask, and overlay. The improved model usually produced stronger saliency regions and cleaner object focus, although some predictions remained blurry because the model was trained from scratch at 128 x 128 resolution.


Add generated examples from `runs/<run-name>/evaluation/`:

- Input image
- Ground-truth mask
- Predicted saliency mask
- Overlay

## 8. Learnings

Important observations to discuss:

- Whether masks align with object boundaries.
- Common failure cases such as small objects, cluttered backgrounds, or low contrast.
- Tradeoffs between training stability, augmentation, and output sharpness.

## 9. Conclusion

This project demonstrates a complete deep learning workflow for SOD, including data preparation, model design, training, evaluation, visualization, and interactive inference.
