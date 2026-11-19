# TrashNet preparation

Source: [Gary Thung and Mindy Yang's TrashNet repository](https://github.com/garythung/trashnet), Stanford CS229 (2016).

Pinned revision: `6fa2b878c6c1b4304b91109070ce0edf9279bb31`.

Original resized archive SHA-256: `0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2`.

The upstream repository publishes an MIT license (copyright 2017 Gary Thung). Its license is preserved in [TRASHNET-LICENSE](TRASHNET-LICENSE); the source README and license are also downloaded under `raw/`. Credit both dataset authors when reporting results.

## Audited contents

All 2,527 original JPEGs are readable. Three exact decoded-pixel duplicate pairs have conflicting labels; all six images are excluded from the manifests, with originals preserved:

- `glass/glass115.jpg` and `metal/metal91.jpg`
- `glass/glass176.jpg` and `plastic/plastic152.jpg`
- `glass/glass389.jpg` and `plastic/plastic332.jpg`

There are 25 perceptual-similarity candidate pairs at pHash Hamming distance at most 4. Their connected groups stay within a single partition. They are not automatically removed or relabeled. The generated contact sheet was inspected: many pairs are matching paper views; some, including a metal/plastic pair, are false positives. Conservative grouping remains in place.

Thirty training samples (five per class) were also visually inspected. This is an audit sample, not a full semantic label review. Some classes contain visually ambiguous or mixed-material items. Physical-item/session IDs are absent from the source, so same-item separation cannot be guaranteed by hashing.

| Class / index | Original | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| cardboard / 0 | 403 | 281 | 62 | 60 |
| glass / 1 | 501 | 350 | 73 | 75 |
| metal / 2 | 410 | 288 | 61 | 60 |
| paper / 3 | 594 | 414 | 90 | 90 |
| plastic / 4 | 482 | 336 | 72 | 72 |
| trash / 5 | 137 | 96 | 20 | 21 |
| **Total** | **2,527** | **1,765** | **378** | **378** |

## Reproduction and loading

```powershell
.\.venv\Scripts\python.exe scripts/prepare_trashnet.py
```

The script checks the pinned archive checksum, verifies JPEG integrity and expected counts, audits exact and perceptual duplicates, and uses `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`: 14 folds train, 3 validation, 3 test, approximately 70/15/15. Byte hashes, decoded-pixel hashes, and perceptual group IDs are checked for cross-split leakage.

Outputs:

- `processed/manifest.csv`: repository-relative paths, integer labels, checksums, dimensions, perceptual group IDs, and split assignments.
- `processed/class_names.json` and `processed/class_to_index.json`: fixed class order.
- `processed/summary.json`: source, checksum, configuration, counts, and limitations.
- `reports/audit.json`: exclusions and perceptual candidate pairs.
- `reports/training_samples.jpg` and `reports/duplicate_review.jpg`: generated visual review sheets.

Images stay in their original folders; manifests avoid duplicating image files. RGB conversion, resizing, normalization, and training-only augmentation happen in the streaming loader:

```python
from trashvision.data import load_split, class_names

train_ds = load_split("train", batch_size=16, augment=True)
val_ds = load_split("val", batch_size=16)
names = class_names()
```

Integer labels require sparse categorical cross-entropy. Keep test data out of hyperparameter and threshold choices. TrashNet is imbalanced (especially its small trash class), has controlled backgrounds, and contains no bounding-box annotations.
