# Model comparison

| model | val_f1 | test_accuracy | test_precision | test_recall | test_f1 | train_val_acc_gap | train_minutes | size_mb |
|---|---|---|---|---|---|---|---|---|
| resnet50 | 0.9909 | 0.986 | 0.9864 | 0.9852 | 0.9858 | 0.0087 | 11.2916 | 94.3699 |
| efficientnet_b0 | 0.9887 | 0.986 | 0.9864 | 0.9852 | 0.9858 | 0.0057 | 3.7894 | 16.3458 |
| mobilenet_v3 | 0.9864 | 0.9814 | 0.984 | 0.9787 | 0.981 | 0.0128 | 3.542 | 17.0292 |
| custom_cnn | 0.8591 | 0.9023 | 0.9 | 0.9025 | 0.9011 | -0.0141 | 4.3176 | 1.7026 |

**Selected for deployment:** `resnet50` (highest validation F1).

The train/validation gap indicates overfitting. Training accuracy is measured on augmented images, so the gap can be negative.
