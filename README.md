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

## Hardware and status

The checked Windows session exposes an Intel i9-11900H CPU with 4 cores / 8 threads, approximately 4.5-5 GB dynamically reported RAM, and virtual display adapters. No CUDA GPU is visible. This describes the execution session, not necessarily the physical laptop. See [hardware.json](project-planning/hardware.json) and [environment-check.json](project-planning/environment-check.json).

Keras 3.15.1 / TensorFlow 2.20.0 was verified on CPU. Native Windows TensorFlow versions after 2.10 do not support CUDA GPU training; a later GPU setup needs a separate decision, such as WSL2. [TensorFlow installation documentation](https://www.tensorflow.org/install/pip)

Environment and data preparation are complete. A disposable two-image training check validates the backend and model serialization; no baseline model has been trained and no accuracy target has been evaluated. The camera application and W&B sweeps remain to be implemented.

Project decisions and remaining work: [context](project-planning/context.md) and [to-do list](project-planning/todolist.md).
