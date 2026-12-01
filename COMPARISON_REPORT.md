# Model Comparison Report: Bird vs Drone

## Setup
- Data: 2662 training, 442 validation and 215 test images.
- Input: 224x224, scaled to [0, 1], with augmentation on training images.
- Class-weighted loss, early stopping and checkpointing on validation loss (maximum 25 epochs).
- Trained on a Kaggle GPU.

## Results
| Model | Val F1 | Test accuracy | Test precision | Test recall | Test F1 | Test errors (of 215) | Train time (min) | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| **ResNet50** | **0.9909** | 98.60% | 0.9864 | 0.9852 | 0.9858 | 3 | 11.3 | 94.4 |
| EfficientNetB0 | 0.9887 | 98.60% | 0.9864 | 0.9852 | 0.9858 | 3 | 3.8 | 16.3 |
| MobileNetV3 | 0.9864 | 98.14% | 0.9840 | 0.9787 | 0.9810 | 4 | 3.5 | 17.0 |
| Custom CNN | 0.8591 | 90.23% | 0.9000 | 0.9025 | 0.9011 | 21 | 4.3 | 1.7 |

Precision, recall and F1 are macro averages.

## Per-model test errors
| Model | Birds predicted as drone (of 121) | Drones predicted as bird (of 94) |
|---|---|---|
| ResNet50 | 1 | 2 |
| EfficientNetB0 | 1 | 2 |
| MobileNetV3 | 0 | 4 |
| Custom CNN | 12 | 9 |

## Analysis
- **Transfer learning clearly helps.** The pretrained models made 3-4 test errors, against 21 for the Custom CNN.
- **Generalization.** The train/validation accuracy gap at the saved epoch is small for the pretrained models
  (ResNet50 0.0087, EfficientNetB0 0.0057, MobileNetV3 0.0128), so there is little sign of overfitting.
  The Custom CNN gap is negative (-0.0141); training accuracy is measured on augmented images.
- **ResNet50 and EfficientNetB0 tie on the test metrics.** EfficientNetB0 is about 6 times smaller and
  trained about 3 times faster.

## Selected model: ResNet50
It has the highest validation F1, the selection rule fixed before testing. The lead over EfficientNetB0
(0.9909 vs 0.9887) is very small, about one validation image. EfficientNetB0 is a good alternative
where model size matters.

## Limitations
- The test set has only 215 images, so differences of one or two errors are not meaningful.
- Results come from a single training run per model.
- The classifier only knows two classes; any other object is still labelled bird or drone.
