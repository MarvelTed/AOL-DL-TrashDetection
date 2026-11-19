# Trash Vision Project Context

Created: 2026-11-18

Implementation checklist: [todolist.md](todolist.md).

## User intent and current authorization

The user wants a camera-based trash recognition project with a model they can define and tweak themselves, like `preprice3.ipynb`, and parameter sweeps like `Sesi4_WandB_Image.ipynb`.

The initial exchange was explicitly a discussion. The follow-up requested saving the to-do list and context in a dedicated folder. On 2026-11-19, the user authorized hardware inspection, environment setup, and TrashNet preparation. Those setup tasks are now complete; baseline model training and camera implementation remain future work.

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

## Agreed first-version decisions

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

## Proposed technical decisions

- Use Keras and a manually defined CNN trained from random initial weights; pretrained weights are not required for the proposed baseline.
- Start with RGB, 128 x 128 images and float32 normalization to [0, 1]. These are initial choices to evaluate.
- Start with convolution/pooling blocks, Flatten, Dense, Dropout, and softmax.
- Put model construction in `build_model(config, num_classes)` for manual editing and W&B sweeps.
- Keep exactly the six dataset classes. No-object and uncertain are application states, not additional learned categories. Skip classifier predictions when localization finds no valid foreground. A confident softmax prediction cannot by itself establish that an object is trash.
- Preserve a fixed class mapping and data split manifest. Keep duplicates, related physical objects, and capture sessions together to prevent leakage.
- Use validation data for sweeps, early stopping, checkpoint selection, and threshold choice. Keep test data for final evaluation.
- Start with about 12 random sweep trials and optimize validation macro-F1; inspect per-class precision/recall and confusion matrices as well as accuracy.
- Save the selected model as `.keras`, alongside class mapping and preprocessing metadata; optionally use W&B model artifacts.
- Load the model once in an OpenCV camera application. Predict using trained weights without retraining on each frame.
- Match color, size, normalization, and batch dimension to training; evaluate the effect of foreground cropping because the training images and camera crops may differ.
- Smooth predictions over several frames and choose uncertainty thresholds using validation examples. Softmax confidence alone does not reliably identify unfamiliar objects.

## Camera pipeline

```text
Webcam frame -> foreground localization -> object crop -> RGB -> resize -> normalize
             -> custom trained CNN -> six class scores -> square and displayed result
```

References: [Keras saving/loading](https://keras.io/guides/serialization_and_saving/) and [OpenCV camera capture](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html).

## Constraints and open decisions

- TrashNet's white background differs from real camera scenes; dataset accuracy does not establish real camera performance.
- Use camera captures for separate development and final evaluation, including empty scenes and non-trash objects. Under the dataset-only training scope, camera captures are not classifier training data. The earlier suggestion to retrain on locally collected images is deferred unless the user changes that scope.
- Reserve unseen physical items and recording sessions for final evaluation.
- Local hardware training and laptop webcam use are confirmed. Visible-session hardware has been recorded in `hardware.json`; the CPU backend was verified. The agreed numerical targets below remain to be assessed after baseline training.
- Material classification does not automatically establish recyclability or disposal instructions; local disposal rules are outside the discussed scope.
- A custom detector is possible but needs substantially more design and training work. A single-box model is an intermediate exercise, not a complete multi-object detector.

## Agreed acceptance targets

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

## Handoff status

The next step is to build the editable baseline Keras CNN using the prepared loader and the original `preprice3.ipynb` as the architectural reference. No baseline classifier has been trained, no accuracy targets have been measured, and no camera application or W&B sweep has been run. The disposable training-batch verification is an environment check, not a project model. Original notebooks remain preserved.
