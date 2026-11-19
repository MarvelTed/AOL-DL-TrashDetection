# Trash Vision Project Context

Created: 2026-11-18

Implementation checklist: [todolist.md](todolist.md).

## Current scope (updated 2026-11-19)

The user authorized both EfficientNetB0 and MobileNetV3Small, then explicitly replaced real-time webcam use with picture input: send a picture and predict its material. The active first version is single-image, single-main-item classification with a local file CLI and upload API. No webcam, moving box, foreground extraction, or continuous inference is required. The historical camera decisions below are superseded.

Keep the six TrashNet classes, fixed split, custom-CNN reference, local training, editable settings, validation-only selection, held-out test reserve, and local-only Git publication decision. Dataset macro-F1/recall goals remain; camera localization/FPS/empty-scene targets no longer apply. A classifier without a background class cannot reliably establish that an unfamiliar picture contains trash.

## Latest results and next steps (2026-11-19)

| Model | Validation accuracy | Validation macro-F1 | Trash recall | Selected epoch |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 50.53% | 0.4527 | 5.0% | 10 |
| EfficientNetB0 | 91.80% | 0.9024 | 70.0% | 9 |
| MobileNetV3Small | 86.51% | 0.8244 | 45.0% | 10 |

These are validation/checkpoint-selection results on 378 images; the reserved 378-image test set and independent submitted pictures have not been evaluated. EfficientNetB0 remains the default local picture classifier. Preserve all three models and the current split. The full source of these figures is reports/transfer_comparison.json.

W&B sweep support is now implemented; 12 EfficientNet trials completed online. The original model remains selected because sweep-best macro-F1 0.8983 is below its 0.9024. Vite port 5173 CORS, a typed API contract and frontend handoff are implemented. Deployment packaging/instructions are prepared; actual container build, public deployment and frontend UI integration remain pending.

After tuning, freeze the checkpoint/configuration, then evaluate the held-out test set and an independent picture set. Keep validation, test and real-picture results separate. No new dataset is needed just to replace video with picture input; adding categories or multi-object localization would be a separate scope change. No new training, API implementation or evaluation was performed as part of this checklist/results update.

## User intent and current authorization

The user wants a picture-based trash classifier with editable local models and parameter sweeps. The original request used a webcam; the latest request explicitly replaces that with sending a picture for prediction. Preserve the model-control principles in `preprice3.ipynb` and sweep structure in `Sesi4_WandB_Image.ipynb`.

The initial exchange was explicitly a discussion. The follow-up requested saving the to-do list and context in a dedicated folder. On 2026-11-19, the user authorized hardware inspection, environment setup, and TrashNet preparation. Those setup tasks are complete. The user then authorized building the CNN baseline and requested separate Git commits. They subsequently changed GitHub publication to local commits only. The initial baseline has now been implemented and trained; the camera implementation was later superseded by picture input.

## Existing notebooks inspected

### preprice3.ipynb

- Keras image classification using a rice dataset organized into class folders.
- Grayscale 250 x 250 images, float32 normalization by 255, and one-hot labels.
- Approximately 80/10/10 train/validation/test split with random state 42, without stratification.
- Manually defined Sequential architecture: Conv2D(8, 5 x 5), MaxPool, Conv2D(32, 5 x 5), MaxPool, Flatten, Dense(64), Dense(32), and a softmax class output.
- Adam, categorical cross-entropy, accuracy, 10 epochs, and batch size 32.
- Test evaluation and training/validation curve plots.

Preserve the essence: personally define the layers, train the model, evaluate it, and use its learned weights for new predictions.

### Sesi4_WandB_Image.ipynb

- Includes an Iris/random-forest example with W&B logging, joblib artifacts, and commented API/container examples.
- The relevant later section defines a custom PyTorch Fashion-MNIST CNN with configurable filters, training/evaluation functions, and a W&B training function using `wandb.config`.
- Runs a random sweep over learning rate, batch size, and filter count, with 12 trials and two epochs per trial in the example.
- Uses weighted validation F1. The proposed trash project uses macro-F1 so each class contributes equally.

Adapt the sweep structure to Keras to remain close to the rice notebook. The Iris model and joblib format are not the proposed neural-network deployment path.

## Historical first-version camera decisions (superseded)

User-confirmed decisions:

- Use a laptop webcam and recognize one object at a time.
- Use only the classes available in the dataset: cardboard, glass, metal, paper, plastic, and trash for the proposed TrashNet baseline. The earlier proposal to add a background class is withdrawn.
- Train on the user's own hardware for now; deployment may come later. The execution session exposes 4 CPU cores / 8 threads, approximately 4.5-5 GB RAM, and virtual display adapters with no CUDA GPU. This may differ from the physical laptop; details are in `hardware.json`.
- The user accepted the recommended first-version approach and initial acceptance targets after requesting help defining them.

The agreed camera display uses a square box that follows the single detected object.

TrashNet has class labels but no object-location labels. Agreed first approach: use a stationary webcam and controlled background, capture an empty-background reference, extract a foreground candidate, form an object crop, and classify it using the custom Keras CNN. The displayed square encloses the candidate. OpenCV supplies localization; the custom CNN supplies all six-class material predictions. Avoid updating the background reference while an object is present, so stationary items remain visible to the localizer.

The user accepted this controlled setup for the first version. It uses foreground extraction for localization; general-purpose learned localization remains a later option. Hands, shadows, lighting changes, and camera movement can interfere. If the approach is insufficient or the user wants localization learned by the neural network, use bounding-box-annotated data and revise the model and dataset plan. Multiple-object detection remains optional.

Reference: [OpenCV background subtraction](https://docs.opencv.org/4.x/d1/dc5/tutorial_background_subtraction.html).

## Dataset sources researched during the discussion

| Dataset | Description | Role |
| --- | --- | --- |
| [TrashNet](https://github.com/garythung/trashnet) | Original release: 2,527 images across cardboard, glass, metal, paper, plastic, and trash; objects against white backgrounds. | Recommended first classification dataset. |
| [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) | 4,752 landfill-environment images across nine categories: cardboard, food organics, glass, metal, miscellaneous trash, paper, plastic, textile trash, and vegetation. UCI lists CC BY 4.0. | Optional classification experiments with more realistic imagery. |
| [TACO](https://github.com/pedropro/TACO) | Litter in varied environments with COCO-format object annotations. The published release reports 1,500 images and 4,784 annotations. | Optional detection phase. |

Original TrashNet download: [dataset-resized.zip](https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip).

TrashNet and RealWaste provide image-level categories, not detector bounding-box labels. TACO supplies object annotations, but many categories have few examples and may need deliberate merging or exclusion. Published counts describe releases, not every future download. Verify actual downloaded contents, attribution, and licensing during preparation. Define consistent label mappings before combining datasets.

## Technical decisions (adapted to picture input)

- Use Keras and a manually defined CNN trained from random initial weights; pretrained weights are not required for the proposed baseline.
- Start with RGB, 128 x 128 images and float32 normalization to [0, 1]. These are initial choices to evaluate.
- Start with convolution/pooling blocks, Flatten, Dense, Dropout, and softmax.
- Put model construction in `build_model(config, num_classes)` for manual editing and W&B sweeps.
- Keep exactly the six dataset classes. Predict one material for a whole valid picture; there is no foreground gate or learned background/unknown class. A high score does not establish that an unfamiliar image contains trash.
- Preserve a fixed class mapping and data split manifest. Keep duplicates, related physical objects, and capture sessions together to prevent leakage.
- Use validation data for sweeps, early stopping, checkpoint selection, and threshold choice. Keep test data for final evaluation.
- Start with about 12 random sweep trials and optimize validation macro-F1; inspect per-class precision/recall and confusion matrices as well as accuracy.
- Save the selected model as `.keras`, alongside class mapping and preprocessing metadata; optionally use W&B model artifacts.
- Load a local model once in the picture-upload API, or once per file CLI invocation. Predict using saved weights without retraining per request.
- Decode the submitted image, honor EXIF orientation, convert to RGB, resize with TensorFlow bilinear interpolation to the model metadata size, normalize to [0, 1], and add the batch dimension. There is no foreground crop in the picture workflow.
- Each picture is analyzed independently. Return all six model scores, explaining that they are not calibrated correctness probabilities; no confidence threshold is claimed to recognize unfamiliar objects.

## Historical camera pipeline (superseded by picture input)

```text
Webcam frame -> foreground localization -> object crop -> RGB -> resize -> normalize
             -> custom trained CNN -> six class scores -> square and displayed result
```

References: [Keras saving/loading](https://keras.io/guides/serialization_and_saving/) and [OpenCV camera capture](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html).

## Constraints and open decisions

- TrashNet's white backgrounds differ from submitted pictures; validation accuracy does not establish independent-picture performance.
- Use independent submitted pictures for separate development and final evaluation; task-specific training still uses TrashNet only. Pretrained ImageNet weights supply prior initialization. Unrelated pictures can receive a material label because there is no background class.
- Reserve unseen physical items and related picture sessions for final evaluation.
- Local hardware training and picture-based prediction are confirmed; webcam use is superseded. Visible-session hardware has been recorded in `hardware.json`; the CPU backend was verified. The retained dataset targets remain to be assessed on the held-out test set after final model selection.
- Material classification does not automatically establish recyclability or disposal instructions; local disposal rules are outside the discussed scope.
- A custom detector is possible but needs substantially more design and training work. A single-box model is an intermediate exercise, not a complete multi-object detector.

## Historical acceptance targets (camera-specific rows superseded)

The user accepted these initial targets with the first-version plan. They are goals, not measured performance. The same criteria and protocol are recorded in the checklist.

| Measure | Agreed target |
| --- | --- |
| Held-out dataset macro-F1 | At least 0.80; macro averaging gives each class equal weight. |
| Per-class test recall | At least 0.70 in every class; report support counts, particularly for the small trash class. |
| Camera recognition | At least 80% correct over 120 independent presentations, 20 per class. Record one result after a fixed 1-second settling interval; missing boxes and uncertain results count as incorrect. |
| Localization | At least 90% of camera presentations have IoU at least 0.50 between the tight pre-padding rectangle and a manually marked evaluation box. The displayed square is padded separately. |
| Empty-scene behavior | No material label throughout at least 19 of 20 independent 3-second empty trials. Any label during a trial counts as a failure. |
| Responsiveness | At least 5 completed predictions per second, with 95th-percentile end-to-end frame-to-result latency at most 200 ms over 60 seconds after warm-up. Include localization, preprocessing, inference, and display. |

Use fixed dataset partitions and validation/development sessions for all tuning. Freeze settings before final dataset and camera evaluation. Camera images and manual evaluation boxes are not training data. Use varied physical items and separate final sessions, report counts rather than only percentages, and interpret the small camera test as a prototype check. These are controlled-setup targets, not promises of performance on arbitrary scenes. If the baseline falls short, report the gap before revising targets or changing scope.

## Completed setup (2026-11-19)

- Python 3.11.17 installed under `.tools/python/`, without system Python or registry changes; isolated environment at `.venv/`.
- Keras 3.15.1 with TensorFlow 2.20.0 on CPU. Other installed package versions and verification results are in [environment-check.json](environment-check.json); complete dependencies are pinned in `requirements.txt`.
- Missing Microsoft C++ runtime DLLs were supplied locally from Microsoft's VCLibs package beside the project Python executables. Windows system libraries were not modified. `scripts/setup.ps1` reproduces the local runtime workaround when needed.
- Project-local notebook kernel: **Python (TrashVision)**. Start Jupyter with `.venv/Scripts/python.exe -m jupyterlab` and open `notebooks/01_data_check.ipynb`.
- TrashNet pinned to revision `6fa2b878c6c1b4304b91109070ce0edf9279bb31`; archive SHA-256 `0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2` is verified before preparation.
- All 2,527 images are readable. Three decoded-pixel duplicate pairs have conflicting labels, so all six were excluded; originals remain preserved. Usable total: 2,521.
- Split totals: 1,765 train, 378 validation, 378 test. Twenty-five pHash candidate pairs are grouped using connected components and stratified group folds with seed 42. Some candidates are false positives; they remain conservatively grouped without removal or relabeling.
- No byte-hash, pixel-hash, or perceptual-group overlap across partitions. Physical-item IDs are unavailable, so this does not prove complete same-item separation. The duplicate sheet and 30 training samples were visually inspected; this is not a full semantic annotation audit.
- Fixed manifest and class mappings are in `data/processed/`; source/license and findings are documented in `data/README.md`. Raw images, environment/cache files, preview images, and future model/W&B artifacts are ignored by Git; JSON audit reports and split manifests remain available for version control.
- `trashvision/data.py` streams RGB float32 batches at 128 x 128 normalized to [0, 1], with integer labels and default batch size 16. Use sparse categorical cross-entropy. Horizontal flips, rotation, and zoom apply only to training images; validation and test are unaugmented.
- Dependency compatibility, augmented/validation/test batch shapes and ranges, a disposable two-image training update, and `.keras` save/reload prediction equivalence passed. A repeat preparation run produced an identical manifest checksum.

## CNN baseline completed (2026-11-19)

- `trashvision/model.py` defines `build_model(config, num_classes)` using manually written Keras layers and random weights; `configs/baseline.json` controls architecture and training values.
- Initial architecture: Conv2D(8, 5 x 5), MaxPool, Conv2D(32, 5 x 5), MaxPool, Flatten, Dense(64), Dense(32), Dropout(0.3), Dense(6, softmax). Total parameters: 1,731,750. Loss: sparse categorical cross-entropy; optimizer: Adam at learning rate 0.001.
- The initial run used batch size 16, seed 42, training-only augmentation, no class weights, a 10-epoch budget, and early-stopping patience 4. Epoch 10 was the best by validation macro-F1; early stopping did not trigger before the epoch budget.
- `trashvision/training.py` loads only train/validation splits, adds validation macro-F1 to epoch logs before checkpoint/early-stopping callbacks, and reloads the best full checkpoint before reporting. An existing nonempty run directory is protected from overwrite.
- Measured on 378 validation examples: accuracy 0.505291, macro-F1 0.452686. Trash recall is 0.05 (1/20), and cardboard recall is 0.774194 (48/62). The baseline needs improvement; these are validation results used during checkpoint selection, not final acceptance results.
- The local run is `artifacts/baseline/`: `best.keras`, `metadata.json`, `metrics.json`, `history.csv`, model summary, learning curves, and validation confusion matrix. Model artifacts stay ignored by Git. Small tracked reports and plots are in `reports/`.
- `scripts/train_baseline.py` supports configurable JSON, epoch override, and a fresh output directory. Default outputs are timestamped. No W&B login/upload occurs.
- `notebooks/02_cnn_baseline.ipynb` shows editable configuration, the shared model source, model summary, optional fresh training, validation metrics/plots, and saved-model predictions. Training is disabled by default for inspection; enable `RUN_TRAINING` for a new run. Restart the notebook kernel after editing Python modules.
- Four focused checks passed: macro-F1 including a completely missed class, a custom architecture's probability output, invalid configuration rejection, and existing-output protection. Full notebook execution and saved-model prediction equivalence also passed.
- Next experiments identified from validation findings: training-only class weights, a longer budget with early stopping, architecture/dropout/augmentation comparisons, and Flatten versus global average pooling. Those custom-CNN experiments have not been run. The pretrained comparison is now completed separately below.

## Transfer-learning comparison authorized by the user

After the custom CNN baseline, the user wants to try the common alternative of reusing a pretrained model. They initially requested recording the idea and then explicitly authorized using both EfficientNetB0 and MobileNetV3Small. Downloading pretrained weights and training the comparison are now in scope.

Implement separate Keras classifiers using both EfficientNetB0 and MobileNetV3Small, preserving the custom baseline. These are existing CNN architectures that can reuse ImageNet-pretrained features. Replace the original head with a six-class TrashNet head, train the head while the backbone is frozen, then optionally fine-tune selected layers with a lower learning rate. Keep manual control of head architecture, dropout, optimizer settings, training budget, and which layers train; add these to later W&B sweeps.

Use the same fixed split, class mapping, and validation-only selection. Apply each model's documented input preprocessing and input size; the baseline loader produces [0, 1] floats, so account for any preprocessing built into the pretrained application model. Avoid double rescaling. Fine-tuning data remains TrashNet; pretrained initialization itself comes from prior ImageNet training.

Preserve the custom model as the first comparison. Compare macro-F1, per-class recall (especially trash), training time, parameter count/model size, and measured latency, documenting different input sizes and budgets. A pretrained classifier still predicts a category for a crop; it does not by itself add bounding-box prediction. Keep test data reserved until all model/configuration choices are finished.

References: [Keras transfer learning](https://keras.io/guides/transfer_learning/), [MobileNet applications](https://keras.io/api/applications/mobilenet/), [EfficientNet applications](https://keras.io/api/applications/efficientnet/).

## Git publication decision

The user initially requested GitHub publication in sections, then explicitly changed the request to local commits only because the branch has not been published. There is no remote configured. Keep commits local unless the user later requests publication and supplies or configures a destination.

## Pretrained classifiers and picture workflow completed (2026-11-19)

- Added EfficientNetB0 and MobileNetV3Small using ImageNet weights downloaded to `.tools/keras/`. Configurations expose the editable head, dropout, learning rates, image size, batches, epoch budgets, seeded cached views, class weighting, and optional fine-tuning.
- Both use 224 x 224 RGB inputs and preserve the six-class mapping and exact manifest used by the custom baseline. The loader still defaults to 128px for the custom CNN. Saved pretrained models accept [0, 1] floats and contain Rescaling(255) before their built-in preprocessing, avoiding double normalization.
- For the measured runs, frozen encoders extracted one clean and one seeded augmented view of each of 1,765 training images (3,530 feature rows) and clean features for 378 validation images. Views remain fixed across head-training epochs. Heads are Dense(128, ReLU), Dropout(0.3), six-class softmax; Adam at 0.001, batch size 16, seed 42, ten head epochs, no class weights, no backbone fine-tuning.
- EfficientNetB0: best head epoch 9, validation accuracy 0.917989 / macro-F1 0.902447 / trash recall 0.70 (14/20), 4,214,313 parameters with 164,742 head parameters trainable. MobileNetV3Small: best head epoch 10, accuracy 0.865079 / macro-F1 0.824427 / trash recall 0.45 (9/20), 1,013,750 parameters with 74,630 trainable.
- Validation macro-F1 selects EfficientNetB0 for the picture API. The selected pointer is local at `artifacts/selected_model.json`; full checkpoints and metadata are under `artifacts/transfer-comparison/<backbone>/`. The custom baseline is preserved. No test-set model evaluation has occurred.
- Comparison reports are `reports/transfer_comparison.md`/`.json`, individual metrics and plots. Warm picture-processing measurements include decoding/orientation/RGB/resize/forward on the same validation JPEG, after startup; they exclude network/upload and are not video benchmarks. Inputs, pretraining, augmentation policy and budgets differ from the custom baseline, so this is not a controlled architecture-only ablation.
- Optional fine-tuning is implemented: unfreeze the configured last backbone layers, keep BatchNormalization frozen and in inference mode, compile at a lower learning rate, and retain the frozen checkpoint unless validation macro-F1 improves. A separate tiny synthetic/random-weight check exercised this path; it is not a TrashNet fine-tuning experiment or accuracy result.
- `trashvision/predict.py` implements shared single-image preprocessing and model inference. `scripts/predict_image.py` predicts a local file. `scripts/serve_images.py` starts a local FastAPI upload endpoint at 127.0.0.1:8000; `/docs` provides file upload, `/health` reports readiness, and `POST /predict` accepts multipart field `file`.
- JPEG/PNG/WebP are supported up to 10 MiB and 25 megapixels. EXIF orientation is honored, alpha/grayscale inputs become RGB, and model metadata controls size/class order. The response includes material label, top score, all six scores, model name and observed processing time. No box, segmentation or multi-object output is promised. Model scores are not calibrated correctness probabilities.
- `notebooks/03_transfer_and_pictures.ipynb` exposes configurations and model source, optional training, comparison and picture prediction. It executed without retraining. Nine baseline/preprocessing/export/upload checks plus one optional-fine-tuning integration check passed. A real local HTTP request loaded the selected EfficientNet model and verified successful upload, docs/health, invalid file and missing file responses; the temporary server was stopped. Evidence: `picture-api-check.json`.
- API dependencies (FastAPI, Uvicorn and python-multipart) are recorded in requirements.in and the frozen Windows requirements.txt. No external image-analysis API is used, no public deployment or GitHub publication occurred, and all model/feature/pretrained-weight files remain ignored by Git.

## W&B and deployment preparation completed (2026-11-19)

- Existing W&B credentials were available; no key was printed or added to the repository. Twelve real EfficientNet frozen-head trials ran and synced under entity marvel-tedyanto-binus-university, project trashnet-classification, sweep zkawc5eu. The server reported FINISHED and twelve finished runs after the bounded sweep was stopped.
- Actual server/dashboard host comes from the SDK, currently https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/sweeps/zkawc5eu. Do not hardcode a different W&B host when recording links.
- The best trial, thhwyvnv, reached validation accuracy 0.917989, macro-F1 0.898315 and trash recall 0.65. It uses head [128], dropout 0.3, learning rate 0.001, batch 32, balanced class weights, 15-epoch cap and best epoch 15. Original EfficientNet remains the serving/deployment model because its macro-F1 is 0.902447 and trash recall 0.70. Test data remains unevaluated.
- Trial checkpoints and summaries remain under artifacts/wandb-efficientnet-sweep/. Winner export was recovered with scripts/finalize_sweep.py without retraining, and image-based validation matched cached-head F1. Small image validation batches keep export verification bounded. Reports: reports/wandb_sweep.md and .json.
- Editable sweep JSON exists for EfficientNet, MobileNet and the custom CNN. Only EfficientNet ran online. Cached-head sweeps validate source identity and forbid changing frozen encoder/view/seed fields without re-extraction. Each trial uses a new head and optimizer. Epoch logs and selected checkpoint metrics are sent to W&B; raw images, pretrained weights and model binaries were not uploaded.
- The user confirmed Vite/Node development on port 5173. Default CORS origins are http://localhost:5173 and http://127.0.0.1:5173. Production origins use TRASHVISION_ALLOWED_ORIGINS. API response models now give the frontend team an explicit schema.
- scripts/serve_images.py supports --host and reads PORT. Local binding remains 127.0.0.1; Docker starts it on 0.0.0.0. Localhost is not a URL that remote teammates can use to reach the owner's laptop.
- Deployment files: Dockerfile, .dockerignore, requirements-api.in/.txt (Linux x86_64 inference-only lock), scripts/package_deployment.py and deployment/environment.example. The generated deployment/model/ bundle contains the retained model, metadata and checksums and is ignored by Git; Docker context includes only the required package.
- Thirteen tests passed. A native local server loaded the packaged model, served an image upload and checked Vite CORS; see project-planning/deployment-check.json. Docker is not installed, so no container build/run was verified. There is no public cloud endpoint or registry/GitHub publication. The deployment guide is a concrete manual route using a prebuilt image on Render, not an assertion that deployment happened.
- Handoff/tutorials: docs/sweeps.md, docs/deployment.md, docs/frontend-contract.md, docs/frontend-client.ts and deployment/openapi.json. The frontend is built by other people; provide these plus the actual deployed HTTPS base URL when available.

## Handoff status

W&B sweep support and a real 12-trial experiment are complete. The original EfficientNet model stays selected. Backend CORS, typed OpenAPI/TypeScript handoff and a verified native deployment bundle are ready. Next build/test the Docker image on a machine with Docker, publish/deploy when ready, configure the frontend's production origin and provide its developers the real HTTPS API URL. Do not claim a live public endpoint or tested Docker container yet. Keep commits local, and reserve test/independent-picture evaluation until model selection is finished.
