# W&B EfficientNet sweep results

Recorded: 2026-11-19.

[Open the actual W&B sweep dashboard](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/sweeps/zkawc5eu). Twelve runs finished and synced; the sweep is FINISHED. Training was local; W&B recorded parameters and metrics.

| Candidate | Validation accuracy | Macro-F1 | Trash recall |
| --- | ---: | ---: | ---: |
| Original EfficientNetB0 | 91.80% | 0.9024 | 70.0% |
| Best of 12 sweep trials | 91.80% | 0.8983 | 65.0% |

The original model stays selected for picture prediction and the deployment bundle because its validation macro-F1 is higher. A sweep need not improve an existing result. Both candidates have the same rounded accuracy, but class-balanced F1 and trash recall differ. Test data was not evaluated.

The winning sweep configuration uses Dense(128), dropout 0.3, Adam learning rate 0.001, batch size 32, balanced class weights, and a 15-epoch maximum. Its selected checkpoint is epoch 15. Frozen ImageNet features, the two cached training views, seed 42 and the dataset manifest stayed fixed.

## Trials, sorted by validation macro-F1

| Run | Dense units | Dropout | Learning rate | Batch | Class weights | Best epoch | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| [thhwyvnv](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/thhwyvnv) | 128 | 0.3 | 0.001 | 32 | True | 15 | 91.80% | 0.8983 |
| [9vxoyu76](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/9vxoyu76) | 64 | 0.2 | 0.003 | 16 | True | 3 | 91.01% | 0.8964 |
| [98f1imlq](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/98f1imlq) | 128 | 0.5 | 0.001 | 64 | True | 14 | 90.74% | 0.8930 |
| [pb2kxap7](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/pb2kxap7) | 256 | 0.2 | 0.001 | 64 | True | 6 | 90.21% | 0.8899 |
| [ujjxlwrd](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/ujjxlwrd) | 64 | 0.5 | 0.0001 | 16 | False | 15 | 90.21% | 0.8882 |
| [wj5qdgt8](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/wj5qdgt8) | 128 | 0.2 | 0.001 | 32 | False | 7 | 90.48% | 0.8839 |
| [zi4iaihb](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/zi4iaihb) | 128 | 0.2 | 0.003 | 32 | True | 7 | 90.74% | 0.8813 |
| [g8uzns2f](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/g8uzns2f) | 128 | 0.5 | 0.0001 | 16 | True | 15 | 89.42% | 0.8791 |
| [ia55ww4o](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/ia55ww4o) | 256 | 0.3 | 0.0001 | 16 | False | 11 | 89.95% | 0.8789 |
| [912w9a47](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/912w9a47) | 256 | 0.5 | 0.0001 | 64 | True | 14 | 88.89% | 0.8742 |
| [qt35dk8m](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/qt35dk8m) | 128 | 0.3 | 0.003 | 32 | False | 3 | 89.68% | 0.8655 |
| [l2jbzjzm](https://forge.coreweave.com/wandb/marvel-tedyanto-binus-university/trashnet-classification/runs/l2jbzjzm) | 128 | 0.5 | 0.0001 | 64 | True | 15 | 88.10% | 0.8583 |

Full trial configurations, class metrics, dataset/cache checksums and URLs are in [wandb_sweep.json](wandb_sweep.json). The full exported winner is local at artifacts/wandb-efficientnet-sweep/verified-winner-e5052556/best.keras. It was rescored on validation pictures with bounded batches, reproducing cached-head F1; save/reload predictions matched.

The first automatic finalization stopped before validation finished. Finalization was recovered in a fresh process using the existing head checkpoints and a bounded image-validation batch; no trial was retrained. scripts/finalize_sweep.py provides this recovery path. Earlier incomplete exports stay ignored under artifacts/.

Only the EfficientNet sweep was executed. Editable configurations also exist for MobileNetV3Small and the custom CNN; those online sweeps remain unrun.

Next: use the working model for frontend integration. See [the sweep tutorial](../docs/sweeps.md), [deployment guide](../docs/deployment.md), and [frontend handoff](../docs/frontend-contract.md). Docker is unavailable in this environment, so the Linux dependency lock was resolved and the packaged model/API was tested natively, but no container was built and no public service was deployed.
