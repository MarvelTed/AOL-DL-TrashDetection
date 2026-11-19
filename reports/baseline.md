# Initial CNN baseline

Recorded: 2026-11-19. This run was trained locally; commits remain local at the user's request.

The model follows the editable Keras CNN in `preprice3.ipynb`, adapted to 128 x 128 RGB images and six TrashNet classes. The architecture and parameters are in `trashvision/model.py` and `configs/baseline.json`.

The run completed 10 epochs in approximately 168 seconds on the CPU setup. Epoch 10 was selected by maximum validation macro-F1. The validation set contains 378 examples.

- Validation accuracy: **50.53%**.
- Validation macro-F1: **0.4527**.
- Trainable parameters: **1,731,750**.
- Saved checkpoint predictions match after reload.
- Test data was not loaded by the training function or used for model selection; no test or camera accuracy is reported.

| Class | Precision | Recall | F1 | Validation examples |
| --- | ---: | ---: | ---: | ---: |
| cardboard | 0.706 | 0.774 | 0.738 | 62 |
| glass | 0.382 | 0.466 | 0.420 | 73 |
| metal | 0.411 | 0.607 | 0.490 | 61 |
| paper | 0.621 | 0.400 | 0.486 | 90 |
| plastic | 0.486 | 0.486 | 0.486 | 72 |
| trash | 1.000 | 0.050 | 0.095 | 20 |

## Findings and next experiments

The initial validation macro-F1 is below the desired 0.80 held-out-test target, although validation is not the final acceptance evaluation. Trash recall is only 1/20 (5%); material recognition needs improvement before camera deployment. Precision of 1.0 for trash reflects just one predicted trash example and is not evidence of reliable recognition.

The learning curves do not show a large final train/validation accuracy gap, and the best epoch is the last one. This makes a longer run with validation-based stopping worth testing; it does not establish that more epochs will solve the class imbalance or material confusion.

Suggested controlled experiments, using the same validation split:

1. Enable `class_weight` to address the small trash class, using training-label counts only.
2. Increase the epoch budget while retaining early stopping and macro-F1 checkpointing.
3. Compare filter counts, kernel sizes, dropout, and augmentation strength. Changing augmentation strength requires editing the training transforms in `trashvision/data.py`.
4. Compare `pooling="global_average"` against Flatten to reduce parameter count; evaluate the tradeoff rather than assuming improvement.

These experiments have not been run. Keep test data reserved until configuration selection is finished. W&B sweeps are the next planned implementation stage.

## Artifacts and reproduction

Full metrics, configuration, per-class report, confusion matrix, history, dependency versions, and dataset checksums: [baseline.json](baseline.json).

![Learning curves](baseline_learning_curves.png)

![Validation confusion matrix](baseline_validation_confusion_matrix.png)

The local model is `artifacts/baseline/best.keras`; companion metadata, history, and plots are in the same folder. Model binaries are ignored by Git. The report stores the checkpoint checksum.

```powershell
.\.venv\Scripts\python.exe scripts/train_baseline.py --config configs/baseline.json
```

The default command creates a fresh timestamped output directory. Open `notebooks/02_cnn_baseline.ipynb` to inspect the architecture, edit configuration values, train a new run, or run predictions with the saved model.
