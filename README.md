# Aimonk Multilabel Image Classification

## Problem Statement
This is a multilabel classification problem on fashion images.
Each image can have up to 4 attributes present simultaneously.
The goal is to train a deep learning model that predicts which attributes are present in a given image.

---

## Dataset
- ~975 fashion images in the `images/` folder
- `labels.txt` contains 4 binary labels per image
- Label values: `1` = attribute present, `0` = attribute absent, `NA` = information not available

---

## Files
```
├── images/                  ← dataset images
├── labels.txt               ← annotations
├── main.py                 ← model script
├── model_weights.pth        ← saved model (after training)
├── loss_curve.png           ← training loss plot
└── README.md
```

---

## How to Run

### Install dependencies
```bash
pip install torch torchvision matplotlib pillow pandas
```

### Train the model
```bash
python main.py
```
This will produce `model_weights.pth` and `loss_curve.png` and also will produce the inference part of the file where it is testing one image from the dataset.


---

## Approach

### Model
- Used **ResNet50** pretrained on ImageNet (transfer learning)
- Replaced the final FC layer with a Linear layer of 4 outputs
- Used sigmoid activation at inference with threshold = 0.5

### Handling NA Labels
NA values are handled using a binary mask. During loss computation, positions where the label is NA are zeroed out so they contribute no gradient to the model. This way the model is only trained on available information.

### Handling Class Imbalance
The dataset has more `1` labels than `0` labels for most attributes. To fix this, I computed a `pos_weight` for each attribute:
```
pos_weight = number of negatives / number of positives
```
This is passed to `BCEWithLogitsLoss` which upweights the minority class during training.

---

## Results
- Training loss decreased from ~0.55 to ~0.05 over 20 epochs
- Validation loss showed overfitting after epoch 5, which is common with small datasets

---

## What I Would Improve With More Time

1. **Early stopping** — stop training when val loss stops improving to prevent overfitting
2. **Dropout layer** — add before final FC layer to reduce overfitting
