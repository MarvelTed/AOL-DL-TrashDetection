# Trash Vision Project To-Do List

Created: 2026-11-18

Project background: [context.md](context.md).

## 1. Define the first version

- [x] Accept an individual picture and predict the material of one main item; this supersedes laptop-webcam input.
- [x] Keep the dataset's six classes: cardboard, glass, metal, paper, plastic, and trash. Do not add a background training class.
- [x] Train on the user's own hardware for now; deployment is deferred.
- [x] Record CPU, GPU, available memory, and backend compatibility before configuring training.
- [x] Return the predicted material and six class scores for the supplied picture.
- [x] Remove webcam capture, foreground extraction, and moving-box display from the current scope.
- [x] Agree on the initial acceptance targets below. The user accepted the first-version plan.
- [ ] Measure the baseline against the agreed targets and report gaps; changes to targets or scope require an explicit decision.

### Acceptance targets after the switch to pictures

| Measure | Initial target | Evaluation |
| --- | --- | --- |
| Dataset macro-F1 | At least 0.80 | Selected model on the held-out test split; each of the six classes contributes equally. |
| Per-class recall | At least 0.70 for every class | Report per-class test counts and the confusion matrix, especially for the small trash class. |
| Picture input/output | Accept JPEG, PNG and WebP and return a material label plus six scores | Check complete upload/prediction requests, image orientation, RGB conversion, and invalid-file handling. |

The agreed dataset macro-F1 and per-class recall goals remain. Earlier camera recognition, localization, empty-scene gating and frames-per-second criteria are superseded by the user's picture-input request. There is no no-object/background training class; a readable non-trash image can still receive a material prediction. Scores do not prove that the picture contains a supported waste item.

Use validation data to select models/settings; keep test data reserved until selection is finished. Evaluate submitted pictures with one main item separately before claiming performance outside TrashNet. Report picture-processing latency as an observation rather than enforcing the removed real-time target.

## 2. Prepare data and environment

- [x] Set up Keras with a chosen backend, NumPy, scikit-learn, Matplotlib, OpenCV, and W&B; record working dependency versions.
- [x] Download the original [TrashNet archive](https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip).
- [x] Record source, attribution, license, and actual class counts for the downloaded release.
- [x] Inspect corrupted images, inconsistent labels, duplicates, and class imbalance.
- [x] Prepare classifier data using only the six selected dataset classes.
- [ ] Prepare independent submitted-picture evaluation examples with one main item; retain the same six training classes.
- [x] Save a deterministic class-to-index mapping rather than relying on directory enumeration order.
- [x] Create a fixed, approximately 70/15/15 train/validation/test split, stratified where possible.
- [x] Exclude conflicting exact duplicates and keep exact/perceptual duplicate groups together in one split; verify no hash/group overlap across splits.
- [ ] Review further same-item relationships if new evidence becomes available. TrashNet lacks physical-item/session IDs, so complete same-item separation cannot be guaranteed; keep future related pictures together if more data is introduced.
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

## 3a. Transfer-learning comparison

The user subsequently authorized both EfficientNetB0 and MobileNetV3Small. Keep the custom baseline as the reference and train each pretrained classifier on the same fixed split.

- [x] Implement separate EfficientNetB0 and MobileNetV3Small classifiers with editable configurations.
- [x] Reuse the fixed TrashNet split and six-class mapping. ImageNet-pretrained weights provide initialization; task-specific training still uses TrashNet only.
- [x] Replace the original classification head with an editable six-class head; first train the head with the pretrained backbone frozen.
- [x] Implement optional lower-learning-rate fine-tuning of the last backbone layers, keeping BatchNormalization frozen; verify this on a tiny synthetic run. The measured pretrained comparison uses frozen backbones only.
- [x] Use the selected model's required input size and preprocessing, avoiding double normalization of the current [0, 1] loader output.
- [x] Expose head size, dropout, learning rates, fine-tuning policy, batch size, epoch budgets and cached training views in configuration for manual changes and future W&B sweeps.
- [x] Compare validation macro-F1, per-class recall, training time, parameter count/model size, and warm picture-processing latency against the custom baseline; document input sizes and compute budgets.
- [x] Preserve all three model families and comparison reports; test data has not been evaluated and stays reserved until final configuration selection.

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

## 6. Build picture-based prediction

- [x] Implement a shared predictor that loads a local model once and validates its companion class/preprocessing metadata.
- [x] Decode JPEG/PNG/WebP, honor EXIF orientation, convert to RGB, and match the selected model's resize/normalization.
- [x] Add a file-prediction CLI and a local multipart image-upload API with interactive upload documentation.
- [x] Return a label, top score, all six class scores, model name and observed processing time.
- [x] Handle unreadable images, missing uploads and configured file-size/pixel limits; explain that scores are not calibrated correctness probabilities.
- [x] Select EfficientNetB0 using validation macro-F1 and verify that exact artifact through a real local HTTP image upload.
- [x] Document picture-file and upload commands; verify health/docs endpoints, a successful upload, and invalid/missing-file responses on a temporary local server.

## 7. Validate picture-based use

- [ ] Evaluate independent submitted pictures across lighting, viewpoint, distance, and backgrounds, with one main item per picture.
- [ ] Keep examples used for development separate from final evaluation; retain dataset-only task-specific training.
- [ ] Record out-of-domain and ambiguous-material limitations; do not add classes or claim no-object recognition through confidence alone.
- [ ] After model/configuration selection is finished, evaluate the reserved test split against the retained dataset targets.
- [x] Document observed warm picture-processing time, per-class validation errors and reproducible setup/use instructions. Independent-picture accuracy evaluation remains pending.

## 8. Optional extension: learned localization and multiple objects

This is outside the current picture-classification scope. Start it only if the user later requests object locations or multiple objects in an image. TrashNet supplies no bounding-box labels, so a learned localizer requires an annotated dataset such as TACO or a future scope change to add annotations. Align any new dataset taxonomy deliberately.

- [ ] Obtain [TACO](https://github.com/pedropro/TACO), inspect COCO annotations, and define the target categories.
- [ ] Document any merging or exclusion of sparsely represented categories.
- [ ] Annotate bounding boxes for pictures from the intended use environment.
- [ ] As an intermediate exercise, build a custom class-plus-single-box model with classification and localization losses.
- [ ] For multiple objects, design prediction heads, target assignment, losses, and duplicate-box filtering for the chosen detector.
- [ ] Sweep detector parameters and evaluate detection precision/recall, mAP, and per-picture latency.

## Current status

Hardware inspection, project-local Python/environment setup, and TrashNet preparation are complete (2026-11-19). The visible Windows session has 4 CPU cores / 8 threads, approximately 4.5-5 GB RAM, and no CUDA GPU. Python 3.11.17, Keras 3.15.1, and TensorFlow 2.20.0 run on CPU; exact dependencies are saved in `requirements.txt`.

All 2,527 original images are readable. Six exact duplicates with conflicting labels were excluded. The 2,521 usable images are split into 1,765 train / 378 validation / 378 test, with 25 perceptual-similarity pairs grouped to avoid cross-split leakage. A repeat preparation run produced an identical manifest. Class mappings, provenance, audit reports, shared RGB preprocessing, and training-only augmentation are prepared.

The editable baseline CNN is implemented and its initial 10-epoch CPU run is complete. Epoch 10 was selected by validation macro-F1: accuracy 50.53%, macro-F1 0.4527. Trash recall is 1/20, so recognition needs improvement. The saved checkpoint, companion metadata, history, and plots are in `artifacts/baseline/` (ignored by Git). Four behavior checks, model save/reload equivalence, and full notebook execution passed.

The pretrained comparison and picture workflow are complete. EfficientNetB0: 91.80% validation accuracy / 0.9024 macro-F1, best head epoch 9. MobileNetV3Small: 86.51% / 0.8244, best head epoch 10. Both trained frozen heads for ten epochs at 224px using the same manifest. EfficientNetB0 is the default local artifact. The custom baseline remains available.

Use [the picture notebook](../notebooks/03_transfer_and_pictures.ipynb), [transfer configs](../configs/efficientnetb0.json), [comparison report](../reports/transfer_comparison.md), and [README upload/file instructions](../README.md). Ten focused checks passed, the notebook executed, and a real local server request used the selected EfficientNet model; see [picture-api-check.json](picture-api-check.json). Model binaries, pretrained downloads and feature caches stay local and ignored by Git.

W&B sweeps, any further tuning, and final held-out/independent-picture evaluation remain outstanding. Validation results do not establish final test or real-picture performance. Real-time camera work is superseded by the user's picture-input request.

The user changed the publication request to local commits only. Project sections are committed separately; no GitHub remote is configured and no push was performed.
