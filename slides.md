# Slide 1: Problem

Salient Object Detection predicts the most visually important object region in an image as a binary mask.

Unlike object detection, the goal is not to classify every object. The model focuses on the dominant region that attracts attention.

# Slide 2: Pipeline

Dataset pairs -> preprocessing -> augmentation -> CNN encoder-decoder -> BCE + IoU loss -> evaluation -> demo.

Dataset used: 1000 image/mask pairs.

Split:

- Train: 700
- Validation: 150
- Test: 150

# Slide 3: Model

From-scratch PyTorch encoder-decoder:

- 4 convolution + pooling encoder stages
- Bottleneck convolution block
- 4 transposed-convolution decoder stages
- 1-channel sigmoid saliency output
- Optimizer: Adam, learning rate 1e-3
- Loss: Binary Cross-Entropy + 0.5 * (1 - IoU)

# Slide 4: Results

| Run | IoU | Precision | Recall | F1 | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.4096 | 0.5859 | 0.5826 | 0.5808 | 0.2652 |
| Improved | 0.4530 | 0.6495 | 0.6022 | 0.6222 | 0.2300 |

The improved model achieved better IoU, Precision, Recall, F1, and MAE. The main tradeoff was slower inference time.

Add one visual example: input, ground truth, prediction, overlay.

# Slide 5: Demo and Learnings

Demo: upload image -> saliency mask -> overlay -> inference time.

Inference time:

- Baseline: 32.20 ms/image
- Improved: 47.69 ms/image

Key learnings:

- Built an end-to-end image segmentation pipeline
- Learned how preprocessing and mask alignment affect results
- Visualized predictions to debug model behavior
- BatchNorm and Dropout improved segmentation quality
