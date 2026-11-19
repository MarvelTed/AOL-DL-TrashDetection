# Pretrained classifier comparison and picture input

Recorded: 2026-11-19. Models trained locally; commits remain local.

**Default picture classifier: efficientnetb0**, selected using validation macro-F1.

| Model | Input | Validation accuracy | Macro-F1 | Trash recall | Parameters | Warm picture p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| custom_cnn | 128 x 128 | 50.53% | 0.4527 | 5.0% | 1,731,750 | 7.4 ms |
| efficientnetb0 | 224 x 224 | 91.80% | 0.9024 | 70.0% | 4,214,313 | 70.3 ms |
| mobilenetv3small | 224 x 224 | 86.51% | 0.8244 | 45.0% | 1,013,750 | 23.2 ms |

All results use the same 378 validation images and six-class mapping. Test data remains reserved. These are checkpoint-selection results, not held-out test accuracy or a guarantee on submitted pictures.

Pretrained encoders process a clean and one seeded augmented view per training image, cached once. Editable Dense(128), Dropout(0.3), and six-class softmax heads train on 3,530 feature rows. Views stay fixed across head epochs. No backbone fine-tuning was performed in these runs. Saved models include the [0, 1] to [0, 255] adapter before built-in preprocessing.

The baseline uses 128px inputs and a different training/augmentation strategy. Differences reflect initialization, input size, architecture and training strategy together. This is not an architecture-only comparison. Training time includes feature extraction. Warm picture processing excludes startup and HTTP transfer; it is not a video benchmark.

The application accepts one picture containing one main item and returns a material label, top score, six scores, model name and observed processing time. It does not predict boxes or multiple items. A readable non-trash image may still receive a material label; there is no background/unknown training class.

## Local use

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py
```

Open http://127.0.0.1:8000/docs, expand POST /predict, click Try it out, choose an image, and execute.

```powershell
.\.venv\Scripts\python.exe scripts/predict_image.py "C:\path\to\picture.jpg"
```

Use --model artifacts/transfer-comparison/mobilenetv3small/best.keras on either command to choose that model. Selection is stored locally in artifacts/selected_model.json. Model binaries and caches are ignored by Git; metadata.json must remain beside each model.

## Evidence

Full metrics: [comparison](transfer_comparison.json), [EfficientNetB0](efficientnetb0.json), [MobileNetV3Small](mobilenetv3small.json), [custom CNN](baseline.json).

![Validation comparison](transfer_comparison.png)

![EfficientNetB0 validation confusion matrix](efficientnetb0_validation_confusion_matrix.png)

![MobileNetV3Small validation confusion matrix](mobilenetv3small_validation_confusion_matrix.png)

References: [Keras transfer learning](https://keras.io/guides/transfer_learning/), [EfficientNet preprocessing](https://keras.io/api/applications/efficientnet/efficientnet_models/), [MobileNetV3](https://keras.io/api/applications/mobilenet/mobilenet_models/).
