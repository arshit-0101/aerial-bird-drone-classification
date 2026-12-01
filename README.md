# Aerial Object Classification & Detection (Bird vs Drone)

Custom CNN and transfer learning (ResNet50, MobileNetV3, EfficientNetB0) in PyTorch,
optional YOLOv8 detection, and a Streamlit app.

## Folder layout
    data/classification_dataset/{train,valid,test}/{bird,drone}/*.jpg
    data/object_detection_Dataset/...   (images + YOLO .txt labels)
    src/        eda, train, evaluate, yolo
    app.py      Streamlit app
    kaggle_training.ipynb  notebook used for training on a Kaggle GPU
    notebook.ipynb         alternative pipeline notebook for Google Colab (untested)
    reports/               metrics, plots and model comparison

## Run
    pip install -r requirements.txt
    D=data/classification_dataset
    python -m src.eda --data $D
    python -m src.train --data $D            # all four models; a GPU is recommended
    python -m src.evaluate --data $D         # reports + models/best_model.pth
    streamlit run app.py

## YOLOv8 (optional)
Check the class order in a few label files (or the dataset's yaml) before setting --names.

    python -m src.yolo yaml --data data/object_detection_Dataset --names bird drone
    python -m src.yolo train
    python -m src.yolo val
    python -m src.yolo predict --source path/to/image.jpg

## Method
- Images resized to 224x224 and scaled to [0, 1]; pretrained models apply ImageNet
  normalisation internally.
- Augmentation (training only): crop/zoom, flip, rotation, brightness, contrast.
- Class-weighted loss, early stopping and checkpointing on validation loss.
- Transfer learning: head-only warm-up, then full fine-tuning at a low learning rate.
- Best model chosen by validation F1; the test set is used only for reporting.

## Results
| Model | Val F1 | Test accuracy | Test precision | Test recall | Test F1 | Test errors (of 215) | Train time (min) | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| **ResNet50** | **0.9909** | 98.60% | 0.9864 | 0.9852 | 0.9858 | 3 | 11.3 | 94.4 |
| EfficientNetB0 | 0.9887 | 98.60% | 0.9864 | 0.9852 | 0.9858 | 3 | 3.8 | 16.3 |
| MobileNetV3 | 0.9864 | 98.14% | 0.9840 | 0.9787 | 0.9810 | 4 | 3.5 | 17.0 |
| Custom CNN | 0.8591 | 90.23% | 0.9000 | 0.9025 | 0.9011 | 21 | 4.3 | 1.7 |

Precision, recall and F1 are macro averages.

ResNet50 was selected (highest validation F1). See [COMPARISON_REPORT.md](COMPARISON_REPORT.md).

### ResNet50 confusion matrix (test set)
![ResNet50 confusion matrix](reports/resnet50_confusion.png)

### ResNet50 training curves
![ResNet50 training curves](reports/resnet50_curves.png)

### Dataset
![Images per class](reports/class_counts.png)

YOLOv8 detection code is included, but a detector has not been trained.
