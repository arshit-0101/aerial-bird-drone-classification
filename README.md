# Aerial Object Classification & Detection (Bird vs Drone)

Custom CNN and transfer learning (ResNet50, MobileNetV3, EfficientNetB0) in PyTorch,
optional YOLOv8 detection, and a Streamlit app.

## Folder layout
    data/classification_dataset/{train,valid,test}/{bird,drone}/*.jpg
    data/object_detection_Dataset/...   (images + YOLO .txt labels)
    src/        eda, train, evaluate, yolo
    app.py      Streamlit app
    notebook.ipynb  runs the whole pipeline (works in Google Colab)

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
Fill in from `reports/model_comparison.md` after training.
