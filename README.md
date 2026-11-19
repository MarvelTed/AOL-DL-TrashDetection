# Custom Trash Vision

A single-object webcam project using a CNN you define yourself in Keras, with W&B parameter sweeps planned. The first version uses six TrashNet classes and OpenCV foreground extraction for object localization.

## Start using the prepared environment

Run these commands in PowerShell from the repository root:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Open [notebooks/01_data_check.ipynb](notebooks/01_data_check.ipynb) and select **Python (TrashVision)**. In VS Code, select `.venv\Scripts\python.exe` as the notebook interpreter. The original reference notebooks remain at the repository root.

To verify the environment again:

```powershell
.\.venv\Scripts\python.exe scripts/verify_setup.py
```

## Recreate the setup on Windows x64

Prerequisite: [uv](https://docs.astral.sh/uv/getting-started/installation/). Run:

```powershell
powershell -File scripts/setup.ps1
```

The script installs Python 3.11.17 under `.tools/`, creates `.venv/`, installs the exact versions in `requirements.txt`, registers a project-local notebook kernel, prepares TrashNet, and runs verification. It does not change the system Python or Windows registry. It uses Microsoft's app-local runtime DLLs if the C++ prerequisite is missing; it does not modify Windows system libraries.

`requirements.in` lists direct dependencies and version constraints. `requirements.txt` records the complete environment validated on Windows x64; it is not a Linux/GPU dependency lock. Downloads require network access. Locally copied runtime DLLs should be refreshed when recreating or maintaining the environment; package updates do not update those DLLs.

## Data

See [data/README.md](data/README.md) for sources, audit findings, class counts, and split rules. Raw images, environment files, caches, generated preview images, W&B logs, and model artifacts are ignored by Git. Split manifests, class mappings, and JSON audit reports remain available for version control.

The loader in [trashvision/data.py](trashvision/data.py) streams RGB float32 images at 128 x 128, normalized to [0, 1], with integer labels. Use `sparse_categorical_crossentropy` with this loader. Training augmentation uses horizontal flips, rotation, and zoom; validation and test images are never augmented. Batches default to 16, with bounded parallelism and no full-dataset cache.

## Build and train your own CNN

Open [notebooks/02_cnn_baseline.ipynb](notebooks/02_cnn_baseline.ipynb) with the **Python (TrashVision)** kernel. It displays the architecture, exposes editable configuration values, and can inspect or start a training run. Training is disabled by default in the notebook to avoid launching it when you only want to inspect results; set `RUN_TRAINING = True` to train a new run.

Edit the actual Keras layers in [trashvision/model.py](trashvision/model.py). The baseline follows the rice notebook: Conv2D(8, 5 x 5), MaxPool, Conv2D(32, 5 x 5), MaxPool, Flatten, Dense(64), Dense(32), Dropout(0.3), and six-class softmax. It has 1,731,750 trainable parameters and starts from random weights. Restart the notebook kernel after editing module files.

Change [configs/baseline.json](configs/baseline.json) to control filters, kernel size, dense units, activation, dropout, pooling, learning rate, batch size, epochs, early-stopping patience, training augmentation, class weights, and random seed. Integer labels use sparse categorical cross-entropy.

To train from PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/train_baseline.py
```

Each run uses a fresh timestamped directory under `artifacts/`. You can specify `--config path/to/config.json`, `--epochs 10`, and `--output artifacts/my-run`. An existing nonempty output directory is rejected to protect prior results.

The training function loads only train and validation splits. A custom callback logs validation macro-F1 each epoch before checkpointing and early stopping, which both maximize that metric. The selected checkpoint is reloaded before reporting; test data stays reserved for final model selection. [Keras checkpoint documentation](https://keras.io/api/callbacks/model_checkpoint/)

Each run saves `best.keras`, `metadata.json` (class order, preprocessing, configuration, manifest checksum), `metrics.json`, `history.csv`, the model summary, learning curves, and the validation confusion matrix. No W&B login or upload occurs in baseline training. Large model files remain ignored by Git.

Run the focused behavior checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Hardware and status

The checked Windows session exposes an Intel i9-11900H CPU with 4 cores / 8 threads, approximately 4.5-5 GB dynamically reported RAM, and virtual display adapters. No CUDA GPU is visible. This describes the execution session, not necessarily the physical laptop. See [hardware.json](project-planning/hardware.json) and [environment-check.json](project-planning/environment-check.json).

Keras 3.15.1 / TensorFlow 2.20.0 was verified on CPU. Native Windows TensorFlow versions after 2.10 do not support CUDA GPU training; a later GPU setup needs a separate decision, such as WSL2. [TensorFlow installation documentation](https://www.tensorflow.org/install/pip)

Environment/data preparation and the editable CNN baseline are complete. The initial 10-epoch CPU run reached 50.53% validation accuracy and 0.4527 validation macro-F1, selecting epoch 10. These results need improvement, especially trash recall (1/20). No held-out test or camera acceptance target has been evaluated. See [the baseline report](reports/baseline.md) and [editable baseline notebook](notebooks/02_cnn_baseline.ipynb). W&B sweeps and the camera application remain to be implemented.

Project decisions and remaining work: [context](project-planning/context.md) and [to-do list](project-planning/todolist.md).

Git history is organized into separate local commits. The user deferred GitHub publication; no remote is configured and no push was performed.
