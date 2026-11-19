# Trash Picture Classifier To-Do List

Created: 2026-11-18
Updated: 2026-11-19

Project decisions: [context.md](context.md). Setup and use: [README.md](../README.md).

## Current scope

- [x] Accept a picture containing one main item and predict its material.
- [x] Keep six TrashNet classes: cardboard, glass, metal, paper, plastic, and trash.
- [x] Train and run models locally; keep Git commits local until publication is requested.
- [x] Preserve the custom CNN and add editable EfficientNetB0 and MobileNetV3Small classifiers.
- [x] Replace webcam capture, foreground extraction, moving boxes and continuous inference with picture-file/upload prediction.

No dataset change is required solely because inputs are pictures. More classes require suitable labels and retraining; multiple objects with separate labels/boxes require a different detection task. Neither expansion is part of the current scope.

## Recorded model results

| Model | Validation accuracy | Validation macro-F1 | Trash recall | Selected epoch |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 50.53% | 0.4527 | 5.0% | 10 |
| EfficientNetB0 | 91.80% | 0.9024 | 70.0% | 9 |
| MobileNetV3Small | 86.51% | 0.8244 | 45.0% | 10 |

All three results use the same **378 validation images** and fixed six-class mapping. Each run completed ten epochs; the selected epoch maximizes validation macro-F1. EfficientNetB0 is the current default. The **378-image test split has not been evaluated**.

The custom CNN uses random initialization, 128px inputs, and fresh training augmentation each epoch. Pretrained models use ImageNet initialization, 224px inputs, frozen encoders, and one clean plus one fixed augmented view per training image. These results compare practical workflows; they are not a controlled architecture-only comparison. No real-data backbone fine-tuning has been run. The later 12-trial EfficientNet W&B head sweep is recorded below.

Measured evidence: [comparison report](../reports/transfer_comparison.md), [comparison JSON](../reports/transfer_comparison.json), [custom CNN](../reports/baseline.json), [EfficientNetB0](../reports/efficientnetb0.json), and [MobileNetV3Small](../reports/mobilenetv3small.json).

## Completed foundation

- [x] Inspect visible hardware and configure Python 3.11.17 / Keras 3.15.1 / TensorFlow 2.20.0 on CPU.
- [x] Record exact dependency versions and provide a reproducible setup script and project notebook kernel.
- [x] Download and verify the pinned TrashNet archive, license, attribution, image integrity and class counts.
- [x] Audit 2,527 images, exclude six conflicting exact duplicates, and group 25 perceptual-similarity candidate pairs within splits.
- [x] Save a deterministic manifest and class mappings: 1,765 train / 378 validation / 378 test.
- [x] Implement RGB preprocessing, model-specific image sizes, correct normalization, and training-only augmentation.
- [x] Build configurable custom and pretrained classifiers, validation macro-F1 checkpoint selection, and early stopping.
- [x] Implement optional fine-tuning and verify frozen BatchNormalization behavior with a tiny synthetic run.
- [x] Save complete local models, companion metadata, training histories, learning curves and confusion matrices.
- [x] Verify save/reload prediction equivalence, executed notebooks and thirteen focused checks, including browser CORS, API schema and bundle protection.

Physical-item/session IDs are unavailable in TrashNet. Hash/perceptual grouping reduces leakage risk but does not prove complete same-item separation. Review additional relationships if new evidence appears.

## Completed picture backend

- [x] Load the selected model once in the API and validate its class/preprocessing metadata.
- [x] Support JPEG, PNG and WebP, EXIF orientation, RGB conversion and TensorFlow bilinear resizing.
- [x] Provide a file CLI and local `POST /predict` endpoint accepting multipart field `file`.
- [x] Return `label`, `score`, `class_scores`, `model`, `elapsed_ms` and `score_note`.
- [x] Provide `GET /health` and interactive file upload through `/docs`.
- [x] Handle missing uploads, unreadable pictures, and the configured 10 MiB / 25-megapixel limits.
- [x] Select EfficientNetB0 using validation macro-F1 and verify it through a real local HTTP upload.
- [x] Record the live check in [picture-api-check.json](picture-api-check.json); the temporary verification server was stopped.

The backend predicts one category for the whole picture. It has no background/unknown class; a valid unrelated picture can still receive a material label. Scores are not calibrated probabilities of correctness.

## Completed: W&B sweep support and first online experiment

Twelve EfficientNet head trials completed and synced to the saved W&B account. Best sweep macro-F1: 0.8983; original EfficientNet: 0.9024. Keep the original serving checkpoint. See [sweep results](../reports/wandb_sweep.md) and [how to run/inspect sweeps](../docs/sweeps.md).

- [x] Adapt the sweep pattern in `Sesi4_WandB_Image.ipynb` to the current Keras training functions.
- [x] Provide editable sweep configurations for the custom CNN, EfficientNetB0 and MobileNetV3Small; use architecture-appropriate parameters.
- [x] Start with a bounded EfficientNet head sweep of approximately 12 random trials, subject to CPU budget.
- [x] Provide sweep controls for head learning rate, dense units, dropout, batch size, class weighting and epoch budget; the completed sweep varied the first five with a 15-epoch cap; retain custom convolution parameters for custom-CNN trials.
- [x] Create a fresh model/head and optimizer per trial and reuse the exact fixed split.
- [x] Reuse frozen feature caches only when backbone, weights, input size, preprocessing, training views, seed and manifest match; regenerate when those inputs change.
- [x] Maximize validation macro-F1 and log accuracy, loss, per-class recall, configuration, dataset identity and selected epoch.
- [x] Save each trial's best checkpoint and document project/login, launch and result-inspection commands.
- [x] Compare sweep winners against the recorded models without using test results to choose settings.

## Next: deploy and connect the frontend team

The image endpoint already exists. Frontend integration can proceed using the current EfficientNetB0 artifact while model tuning continues.

- [x] Configure CORS for Vite at http://localhost:5173 and http://127.0.0.1:5173, with production origins controlled by TRASHVISION_ALLOWED_ORIGINS.
- [x] Verify CORS preflight and packaged-model uploads; repeat against the real deployed URL before handoff.
- [x] Provide a framework-independent TypeScript FormData client and request/response/error contract for the frontend developers.
- [ ] Frontend team: implement image preview, loading state, material/score display and upload-error handling.
- [x] Define and export the typed response/OpenAPI contract, including all six scores and score limitations.
- [x] Package the selected weights and metadata; add a Dockerfile and Linux-only inference lock.
- [x] Write local, LAN, Docker, registry and Render instructions plus a frontend handoff.
- [ ] On a machine with Docker, build/run the container and verify /health, /docs, POST /predict and CORS.
- [ ] Publish the container to the chosen registry and deploy the service when ready; no public deployment has occurred.
- [ ] Add the production frontend origin and give the team the real HTTPS backend base URL and [frontend contract](../docs/frontend-contract.md).
- [ ] Verify a real frontend upload against that deployed URL.

## Next: validate submitted pictures

- [ ] Collect representative development pictures with one main item, varied backgrounds, lighting and viewpoints.
- [ ] Label and keep a separate final picture-evaluation set with unseen physical items where possible.
- [ ] Keep task-specific training restricted to TrashNet unless a dataset change is explicitly chosen.
- [ ] Record per-class errors, ambiguous/mixed-material items and unrelated-image behavior; do not claim unknown-object rejection from scores alone.
- [ ] Measure complete upload/request-processing time separately from the warm processing timings already reported.

## Next: freeze the model and perform final evaluation

- [ ] Finish any planned sweeps/fine-tuning and freeze the selected configuration and checkpoint.
- [ ] Evaluate that model on the reserved test set after selection; report accuracy, macro-F1, per-class precision/recall/F1, support counts and a confusion matrix.
- [ ] Assess the retained targets: test macro-F1 at least 0.80 and recall at least 0.70 in every class.
- [ ] Evaluate the frozen model on the independent submitted-picture set and report its results separately from TrashNet.
- [ ] Record gaps honestly; if test findings drive further model changes, disclose that the original test set has influenced development.

## Later: package and publish

- [ ] Optionally version selected models and metadata as W&B artifacts.
- [x] Document the current model, typed request contract, environment, deployment and frontend usage.
- [ ] Add the final deployed URL and any later model/test results to that documentation.
- [ ] Deploy or publish to GitHub only when requested; no remote/public deployment is currently configured.

Current state: three reference models trained; one 12-run online EfficientNet sweep completed; original EfficientNetB0 retained; Vite CORS and picture API verified; deployment bundle, Docker files and frontend handoff prepared. Container build/public deployment, actual frontend UI integration and final held-out/independent-picture evaluation remain pending.
