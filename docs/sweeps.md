# Run and inspect W&B sweeps

The first completed sweep is in your saved W&B account:
[EfficientNet head sweep](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/sweeps/zkawc5eu).

Training runs on your computer. W&B selects trial configurations and records metrics; this is not a hosted GPU training service.

## Repeat or edit the sweep

From the repository root, using the prepared environment:

```powershell
.\.venv\Scripts\wandb.exe login
.\.venv\Scripts\python.exe scripts/run_sweep.py --model efficientnetb0 --count 12
```

An existing login can be reused. Enter any required API key in the terminal, not in a notebook, source file, or frontend project. The default project is trashnet-classification under your account's default entity; use --project and --entity to choose another destination.

Edit [configs/sweeps/efficientnetb0.json](../configs/sweeps/efficientnetb0.json) to change the parameter search space. The initial sweep varies head units, dropout, learning rate, batch size and class weighting, with an epoch limit of 15 and early stopping. The objective is **best_val_macro_f1**, maximized.

Alternative configurations and commands:

```powershell
.\.venv\Scripts\python.exe scripts/run_sweep.py --model mobilenetv3small --count 12
.\.venv\Scripts\python.exe scripts/run_sweep.py --model custom_cnn --count 12
```

These alternatives are supported but have not been run as online sweeps in this project. Custom CNN trials train on images and cost more CPU time. The completed sweep used EfficientNet only.

## What to read in the dashboard

1. Open the sweep link printed by the command or stored in artifacts/<sweep-run>/sweep.json.
2. Sort runs by **best_val_macro_f1**, descending. The final epoch's val_macro_f1 may be lower than the selected checkpoint's score.
3. Inspect best_val_accuracy, val_trash_recall, per-class recall summaries, epoch curves, and the sampled parameters.
4. Compare against the original EfficientNet validation macro-F1 of 0.9024. A sweep does not guarantee an improvement.
5. Keep test_set_evaluated false during tuning. Do not use held-out test results to choose parameters.

Each trial starts with a fresh head and optimizer. Transfer sweeps reuse the original frozen feature cache after checking the source configuration, split hash, library versions, cached labels/counts/shapes, and reproduced validation features. The fixed backbone, image size, augmentation views and seed cannot change inside this head-only sweep. Re-extract features or use image-based training when changing those inputs.

The current source runs are artifacts/transfer-comparison/efficientnetb0 and artifacts/transfer-comparison/mobilenetv3small. Prepare those first after recreating the project on a new computer. Training views are one clean and one seeded augmented view, cached once; they stay fixed across epochs.

## Local outputs and recovery

Outputs are under a new timestamped artifacts/sweep-* directory, unless --output selects an empty/new directory. trials.json records completed configurations, metrics and W&B run URLs. The verified export contains the complete image classifier, not just the head; its metadata remains alongside best.keras.

If trials completed but finalization was interrupted, reuse the saved trials:

```powershell
.\.venv\Scripts\python.exe scripts/finalize_sweep.py artifacts/YOUR_SWEEP_DIRECTORY
```

This does not launch trials or retrain models. Do not replace a better known serving model just because a sweep finished; compare validation macro-F1 first.

Source: [W&B sweep SDK workflow](https://docs.wandb.ai/fr/models/ref/sdk-coding-cheat-sheet/sweeps). The installed SDK and your configured W&B server determine the actual dashboard host.

## Try or package a better winner

If a future winner improves validation macro-F1, read exported_model from that sweep directory's summary.json. Start scripts/serve_images.py with --model followed by that path to test it. Pass the same path to scripts/package_deployment.py --model PATH --replace when intentionally updating the deployment bundle, then rebuild/redeploy the container. The sweep does not automatically replace the serving model. The first sweep did not beat the existing model.
