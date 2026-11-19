# Trash Vision Project To-Do List

Created: 2026-11-18

Project background: [context.md](context.md).

## 1. Define the first version

- [x] Use a laptop webcam and recognize one object at a time.
- [x] Keep the dataset's six classes: cardboard, glass, metal, paper, plastic, and trash. Do not add a background training class.
- [x] Train on the user's own hardware for now; deployment is deferred.
- [x] Record CPU, GPU, available memory, and backend compatibility before configuring training.
- [x] Use a square box that follows the detected object.
- [x] Adopt a stationary camera and controlled background with foreground extraction, then classify a square object crop using the custom CNN.
- [x] Agree on the initial acceptance targets below. The user accepted the first-version plan.
- [ ] Measure the baseline against the agreed targets and report gaps; changes to targets or scope require an explicit decision.

### Agreed acceptance targets

| Measure | Initial target | Evaluation |
| --- | --- | --- |
| Dataset macro-F1 | At least 0.80 | Selected model on the held-out test split; each of the six classes contributes equally. |
| Per-class recall | At least 0.70 for every class | Report per-class test counts and the confusion matrix, especially for the small trash class. |
| Camera recognition | At least 80% correct over 120 independent presentations, 20 per class | Record one result after a fixed 1-second settling interval per presentation; missing boxes and uncertain results count as incorrect. Use varied physical items and report per-class counts. |
| Object localization | At least 90% of the 120 presentations have a localization rectangle with IoU at least 0.50 | Compare the tight rectangle before square padding against a manually marked evaluation box. Square padding is only a display/crop choice. |
| Empty-scene behavior | No material label in at least 19 of 20 independent 3-second empty-scene trials | Any material label during a trial counts as a failure. Suppress classification when there is no valid foreground candidate. |
| Camera responsiveness | At least 5 completed predictions per second and 95th-percentile frame-to-result latency at most 200 ms | Measure the full crop/preprocess/localization/inference/display path over 60 seconds after warm-up on the user's hardware. |

Use validation/development data to tune thresholds and localization. Freeze settings before final evaluation. Webcam images and manually marked boxes are evaluation-only under the dataset-only training scope. Keep development and final camera sessions separate. A passing result applies to the controlled setup; it does not establish outdoor or arbitrary-scene performance.

## 2. Prepare data and environment

- [x] Set up Keras with a chosen backend, NumPy, scikit-learn, Matplotlib, OpenCV, and W&B; record working dependency versions.
- [x] Download the original [TrashNet archive](https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip).
- [x] Record source, attribution, license, and actual class counts for the downloaded release.
- [x] Inspect corrupted images, inconsistent labels, duplicates, and class imbalance.
- [x] Prepare classifier data using only the six selected dataset classes.
- [ ] Prepare separate empty-scene and non-trash camera evaluation trials without adding training classes.
- [x] Save a deterministic class-to-index mapping rather than relying on directory enumeration order.
- [x] Create a fixed, approximately 70/15/15 train/validation/test split, stratified where possible.
- [x] Exclude conflicting exact duplicates and keep exact/perceptual duplicate groups together in one split; verify no hash/group overlap across splits.
- [ ] Review any further same-item relationships before baseline training where identifiable. TrashNet lacks physical-item/session IDs, so complete same-item separation cannot be guaranteed; keep future adjacent camera frames together.
- [x] Save a split manifest and random seed for reuse in every sweep trial.
- [x] Start with RGB images at 128 x 128, converted to float32 and normalized to [0, 1].
- [x] Apply augmentation only to training data and inspect sample images and labels.

## 3. Build the editable Keras CNN

- [x] Create a training notebook based on `preprice3.ipynb`, preserving the original.
- [x] Implement `build_model(config, num_classes)` with manually defined layers and random initial weights.
- [x] Start with Conv2D/ReLU and pooling blocks, Flatten, Dense, Dropout, and a softmax class output.
- [x] Make filter counts, kernel size, dense units, dropout, and learning rate configurable.
- [x] Match the loss to the label encoding: categorical cross-entropy for one-hot labels, or sparse categorical cross-entropy for integer labels.
- [x] Train a baseline using validation-based early stopping and best-checkpoint selection.
- [x] Inspect learning curves, validation macro-F1, per-class precision/recall, and a confusion matrix.
- [x] Use validation findings to decide whether to change augmentation, class weighting, architecture, or pooling.

## 3a. Planned comparison: transfer learning

The user requested noting this for implementation after the custom CNN baseline. Do not replace the custom baseline or start this work as part of the current baseline task.

- [ ] Add a separate pretrained-classifier experiment, starting with MobileNetV3Small; optionally compare EfficientNetB0.
- [ ] Reuse the fixed TrashNet split and six-class mapping. ImageNet-pretrained weights provide initialization; task-specific training still uses TrashNet only.
- [ ] Replace the original classification head with an editable six-class head; first train the head with the pretrained backbone frozen.
- [ ] Optionally unfreeze selected backbone layers and fine-tune with a lower learning rate, handling BatchNormalization deliberately.
- [ ] Use the selected model's required input size and preprocessing, avoiding double normalization of the current [0, 1] loader output.
- [ ] Expose head size, dropout, learning rates, freeze/unfreeze policy, batch size, and epochs for manual changes and future W&B sweeps.
- [ ] Compare validation macro-F1, per-class recall, training time, parameter count/model size, and inference latency against the custom baseline; document input sizes and compute budgets.
- [ ] Keep the test set reserved until model/configuration selection is finished; preserve both model families and their reports.

References: [Keras transfer learning guide](https://keras.io/guides/transfer_learning/), [MobileNet models](https://keras.io/api/applications/mobilenet/), and [EfficientNet models](https://keras.io/api/applications/efficientnet/).

## 4. Add W&B sweeps

- [ ] Adapt the Fashion-MNIST custom-CNN sweep pattern in `Sesi4_WandB_Image.ipynb` to Keras.
- [ ] Build a fresh model and optimizer for every trial using the fixed data split.
- [ ] Start with random search and approximately 12 trials, bounded by available compute.
- [ ] Consider learning rates [0.0001, 0.0005, 0.001], batch sizes [16, 32, 64], first-layer filters [16, 32, 48], kernel sizes [3, 5], dense units [64, 128], and dropout [0.2, 0.4, 0.5].
- [ ] Maximize validation macro-F1; log loss, accuracy, per-class results, configuration, and dataset version.
- [ ] Save each trial's best checkpoint and select the model using validation results only.
- [ ] Evaluate the selected model on the held-out test set after selection; keep test results out of sweep decisions.

## 5. Package the model

- [x] Save the selected model as a `.keras` file.
- [x] Save class order, image size, color convention, normalization, training configuration, and any decision threshold alongside it.
- [ ] Optionally version the model and metadata as a W&B artifact.
- [x] Reload the saved model and verify predictions match those produced before saving on the same image.

## 6. Build the webcam application

- [ ] Create a local OpenCV application that loads the model once at startup.
- [ ] Open the webcam, handle frame-read failures, and release camera resources on exit.
- [ ] Implement and evaluate single-object foreground extraction for a stationary camera and controlled background. Capture an empty-background reference and prevent a stationary item from being absorbed into it; provide a reset action.
- [ ] Convert BGR to RGB and match training resize, normalization, and batching exactly.
- [ ] Derive a tight rectangle from the foreground candidate, pad to a square around the object, and handle frame edges. Display the square, one of the six material labels, and the model score. Display no-object or uncertain as application states, not extra learned classes.
- [ ] Choose any rejection threshold using validation examples; do not treat softmax scores as guaranteed correctness.
- [ ] Smooth predictions across a short sequence of frames to reduce flicker.
- [ ] Measure end-to-end latency and adjust image size or inference frequency if necessary.

## 7. Validate the dataset-only model with the camera

- [ ] Prepare separate camera development and final evaluation sessions across lighting, angles, distances, and physical items, within the controlled-background scope. Do not add camera images to training under the current scope.
- [ ] Reserve unseen physical objects and recording sessions for final camera evaluation.
- [ ] Review camera errors and tune preprocessing, localization, and thresholds using development sessions. Keep classifier training restricted to the dataset and final camera sessions held out.
- [ ] Evaluate per-class results, empty-scene false predictions, uncertainty behavior, stability, and latency against the acceptance targets.
- [ ] Document setup, training, sweeps, model loading, camera usage, limitations, and reproducible results.

## 8. Optional extension: learned localization and multiple objects

Start this phase if controlled-background localization is insufficient or multiple objects become part of the scope. TrashNet supplies no bounding-box labels, so a learned localizer requires an annotated dataset such as TACO or a future scope change to add annotations. Align any new dataset taxonomy deliberately.

- [ ] Obtain [TACO](https://github.com/pedropro/TACO), inspect COCO annotations, and define the target categories.
- [ ] Document any merging or exclusion of sparsely represented categories.
- [ ] Annotate bounding boxes for images from the intended camera environment.
- [ ] As an intermediate exercise, build a custom class-plus-single-box model with classification and localization losses.
- [ ] For multiple objects, design prediction heads, target assignment, losses, and duplicate-box filtering for the chosen detector.
- [ ] Sweep detector parameters and evaluate detection precision/recall, mAP, and camera latency.

## Current status

Hardware inspection, project-local Python/environment setup, and TrashNet preparation are complete (2026-11-19). The visible Windows session has 4 CPU cores / 8 threads, approximately 4.5-5 GB RAM, and no CUDA GPU. Python 3.11.17, Keras 3.15.1, and TensorFlow 2.20.0 run on CPU; exact dependencies are saved in `requirements.txt`.

All 2,527 original images are readable. Six exact duplicates with conflicting labels were excluded. The 2,521 usable images are split into 1,765 train / 378 validation / 378 test, with 25 perceptual-similarity pairs grouped to avoid cross-split leakage. A repeat preparation run produced an identical manifest. Class mappings, provenance, audit reports, shared RGB preprocessing, and training-only augmentation are prepared.

The editable baseline CNN is implemented and its initial 10-epoch CPU run is complete. Epoch 10 was selected by validation macro-F1: accuracy 50.53%, macro-F1 0.4527. Trash recall is 1/20, so recognition needs improvement. The saved checkpoint, companion metadata, history, and plots are in `artifacts/baseline/` (ignored by Git). Four behavior checks, model save/reload equivalence, and full notebook execution passed.

Use [the baseline notebook](../notebooks/02_cnn_baseline.ipynb), [model definition](../trashvision/model.py), [baseline config](../configs/baseline.json), and [results report](../reports/baseline.md). Class weighting, longer training, architecture/pooling changes, and a separate pretrained transfer-learning comparison are documented as future experiments; they have not been run. Test data remains reserved. W&B sweeps, camera implementation, and final acceptance-target evaluation remain to be done.

The user changed the publication request to local commits only. Project sections are committed separately; no GitHub remote is configured and no push was performed.
