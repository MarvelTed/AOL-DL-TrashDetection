# Trash Picture Classifier

Send a picture containing one main item and predict one of six material categories: cardboard, glass, metal, paper, plastic, or trash. This version uses individual pictures; webcam capture, moving boxes, and real-time video are outside the current scope.

## Predict a picture

From PowerShell in the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py
```

Open **http://127.0.0.1:8000/docs**. Expand **POST /predict**, click **Try it out**, choose a JPEG, PNG or WebP picture, then **Execute**. The response includes the material label, top model score, all six class scores, selected model, and observed processing time. Upload limits are 10 MiB and 25 megapixels.

For a picture file:

```powershell
.\.venv\Scripts\python.exe scripts/predict_image.py "C:\path\to\picture.jpg"
```

Both commands load the highest-validation-macro-F1 model selected by `scripts/compare_models.py`; the current default is **EfficientNetB0**. Use `--model artifacts/transfer-comparison/mobilenetv3small/best.keras` to choose MobileNetV3Small, or `--model artifacts/baseline/best.keras` for the custom CNN. Keep each model's companion `metadata.json` beside it. `TRASHVISION_MODEL` can also specify a model path.

The API exposes `GET /health` and `POST /predict` with a multipart field named `file`. It runs locally at 127.0.0.1. This work does not deploy a public service.

Each picture should show one main item. The classifier predicts one material for the whole image; it does not locate objects or analyze multiple items separately. A readable non-trash picture may still receive a material label because the dataset has no background/unknown class. Model scores are not calibrated probabilities of correctness.

## Models and measured validation results

| Model | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: |
| Custom CNN | 50.53% | 0.4527 |
| EfficientNetB0 | **91.80%** | **0.9024** |
| MobileNetV3Small | 86.51% | 0.8244 |

These use the same 378 validation images. Test data remains reserved. Pretrained models use ImageNet initialization, 224px inputs, and cached frozen features; the custom model uses random initialization, 128px inputs, and fresh augmentation each epoch. This is a practical workflow comparison, not an architecture-only or matched-compute experiment. It does not establish accuracy on arbitrary uploaded pictures.

See [the comparison report](reports/transfer_comparison.md), [machine-readable comparison](reports/transfer_comparison.json), and [original custom baseline](reports/baseline.md).

## Notebooks and editable models

Start Jupyter:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Select **Python (TrashVision)** and open:

- [01_data_check.ipynb](notebooks/01_data_check.ipynb): prepared images, labels, and augmentation.
- [02_cnn_baseline.ipynb](notebooks/02_cnn_baseline.ipynb): the custom layer-by-layer CNN and its first results.
- [03_transfer_and_pictures.ipynb](notebooks/03_transfer_and_pictures.ipynb): editable pretrained configurations, comparison, and prediction on your picture.

Notebook training is disabled by default so inspection does not launch another run; set `RUN_TRAINING = True` to train. Restart the kernel after editing module files.

Edit the custom architecture in [trashvision/model.py](trashvision/model.py), with parameters in [configs/baseline.json](configs/baseline.json). It follows `preprice3.ipynb`: two Conv2D/MaxPool blocks, Flatten, Dense(64), Dense(32), Dropout, and six-class softmax.

Edit the pretrained head and backbone composition in [trashvision/transfer.py](trashvision/transfer.py), with [EfficientNetB0](configs/efficientnetb0.json) and [MobileNetV3Small](configs/mobilenetv3small.json) configurations. You control head layers, dropout, learning rate, batch size, epochs, patience, cached training views, class weights, and optional fine-tuning.

Frozen training extracts one clean and one augmented view per training image once, then trains the head on cached features. Cached views stay fixed across epochs. The first comparison uses ten head epochs and no backbone fine-tuning. Optional `fine_tune_epochs > 0` unfreezes the last configured backbone layers at a lower learning rate, keeps BatchNormalization frozen, and uses fresh training augmentation. It retains the frozen-head checkpoint unless fine-tuning improves validation macro-F1.

## Train and select models

```powershell
.\.venv\Scripts\python.exe scripts/train_baseline.py
.\.venv\Scripts\python.exe scripts/train_transfer.py --model both --output-root artifacts/my-comparison
.\.venv\Scripts\python.exe scripts/compare_models.py --runs-root artifacts/my-comparison
```

Training outputs must be new/empty directories; existing runs are protected. Transfer training accepts `--model efficientnetb0` or `--model mobilenetv3small` and an optional `--config` for a single model. Defaults create timestamped directories.

Selection uses validation macro-F1. No training function loads the test split. The comparison script verifies that all models used the same split manifest and writes `artifacts/selected_model.json`, which chooses the default local inference model.

Each run saves the complete `best.keras` image classifier, metadata, configuration, metrics, history and plots. Pretrained runs also save a head checkpoint and feature cache. The saved classifiers accept normalized RGB [0, 1]; their [0, 255] adapter and backbone preprocessing are included in the model. Picture inference honors EXIF orientation and uses the same TensorFlow bilinear resizing.

Large images, downloaded weights, feature caches, environments, W&B logs and model binaries are ignored by Git. Small manifests, audit JSON, measured reports and plots are versionable. Original reference notebooks are preserved.

## Recreate the Windows environment

Prerequisite: [uv](https://docs.astral.sh/uv/getting-started/installation/).

```powershell
powershell -File scripts/setup.ps1
```

This installs Python 3.11.17 under `.tools/`, creates `.venv/`, installs `requirements.txt`, registers a project-local kernel, prepares TrashNet, and verifies the environment. It does not recreate trained classifiers; run training and comparison afterward. Python, the Windows registry, and Windows system libraries are not modified globally. Missing C++ runtime DLLs are supplied beside project Python executables from Microsoft's VCLibs package.

`requirements.in` records direct constraints; `requirements.txt` pins the validated Windows x64 environment, including the local upload API. Pretrained weights download into `.tools/keras/`. Refresh local runtime DLLs when maintaining/recreating the environment; Python package updates do not update them.

The inspected Windows session exposes four CPU cores/eight threads, about 4.5-5 GB RAM, and virtual display adapters with no visible CUDA GPU. This may differ from the physical laptop. Keras 3.15.1 and TensorFlow 2.20.0 run on CPU. [Hardware report](project-planning/hardware.json), [original environment check](project-planning/environment-check.json).

## Data and verification

[TrashNet provenance, class counts and audit](data/README.md). Of 2,527 original images, six conflicting exact duplicates are excluded. The 2,521 usable images are split into 1,765 train / 378 validation / 378 test. Perceptual candidates are kept together; physical-item IDs are unavailable, so complete same-item separation is not guaranteed.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Checks cover custom baseline metrics/configuration, existing-output protection, pretrained preprocessing/export, default and 224px loading, EXIF/RGB handling, and real-model upload/error responses. Model save/reload and live local HTTP checks supplement these tests.

Project decisions: [context](project-planning/context.md) and [to-do list](project-planning/todolist.md). A 12-trial W&B EfficientNet sweep is complete; the original model remains selected. Container/public deployment and final test/independent-picture evaluation remain pending. The Flutter frontend is included but requires a running API; no public service has been deployed.

## W&B, frontend handoff and deployment

- [Sweep results and real dashboard](reports/wandb_sweep.md): twelve runs finished; sweep-best F1 0.8983 versus retained original 0.9024.
- [How to run your own sweeps](docs/sweeps.md): editable spaces and commands for EfficientNet, MobileNet and the custom CNN.
- [Open the endpoint and deploy it](docs/deployment.md): local/LAN use, model packaging, Docker and a prebuilt-image Render deployment route.
- [Frontend contract](docs/frontend-contract.md), [TypeScript client](docs/frontend-client.ts), [OpenAPI](deployment/openapi.json): share with the frontend team and supply the real deployed base URL.

The camera-based Flutter client is in `frontend/`. Its API setup and Android emulator/LAN connection instructions are in the [Flutter client section of the frontend contract](docs/frontend-contract.md#flutter-client).

CORS now allows Vite on localhost:5173 and 127.0.0.1:5173; configure production origins with TRASHVISION_ALLOWED_ORIGINS. The packaged model/API was tested natively. Docker is unavailable here, so the container has not been built and no public service has been deployed.
