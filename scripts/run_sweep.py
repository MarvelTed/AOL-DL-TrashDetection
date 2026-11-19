"""Run a bounded online W&B sweep using validation metrics only."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
from datetime import datetime, timezone
import gc
import json
import sys
sys.path.insert(0, str(ROOT))
import keras
import wandb
from trashvision.sweeps import load_frozen_cache, trial_config, train_cached_head, WandbEpochLogger, export_sweep_winner
from trashvision.training import train_baseline, write_json
from trashvision.model import read_config

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["efficientnetb0", "mobilenetv3small", "custom_cnn"], default="efficientnetb0")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--project", default="trashnet-classification")
    parser.add_argument("--entity")
    parser.add_argument("--sweep-config", type=Path)
    parser.add_argument("--source", type=Path, help="Original frozen transfer run containing feature_cache.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / ("sweep-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    entity = args.entity or wandb.Api(timeout=30).default_entity
    spec = json.loads((args.sweep_config or ROOT / "configs/sweeps" / f"{args.model}.json").read_text(encoding="utf-8"))
    source = (args.source or ROOT / "artifacts/transfer-comparison" / args.model).resolve()
    encoder = arrays = identity = None
    if args.model != "custom_cnn":
        base, encoder, arrays, identity = load_frozen_cache(source, args.model)
        write_json(output / "feature_identity.json", identity)
    else:
        base = read_config()
    spec["run_cap"] = args.count
    sweep_id = wandb.sweep(spec, entity=entity, project=args.project)
    sweep_url = wandb.Api(timeout=30).sweep(f"{entity}/{args.project}/{sweep_id}").url
    write_json(output / "sweep.json", {"id": sweep_id, "url": sweep_url, "entity": entity,
                "project": args.project, "model": args.model, "requested_trials": args.count})
    records = []
    def trial():
        with wandb.init(entity=entity, project=args.project, save_code=False,
                        settings=wandb.Settings(init_timeout=60)) as run:
            config = trial_config(base, dict(run.config), custom=args.model == "custom_cnn")
            run.config.update({"resolved_model_config": config})
            directory = output / run.id
            if identity:
                run.summary["feature_cache_sha256"] = identity["feature_cache_sha256"]
                run.summary["manifest_sha256"] = identity["manifest_sha256"]
                result = train_cached_head(config, arrays, directory, run)
            else:
                result = train_baseline(config, directory, extra_callbacks=[WandbEpochLogger(run)])
            metrics = result["validation"]
            run.summary.update({"best_val_macro_f1": metrics["macro_f1"],
                                "best_val_accuracy": metrics["accuracy"],
                                "val_trash_recall": metrics["per_class"]["trash"]["recall"],
                                "selected_epoch": result.get("best_epoch"), "test_set_evaluated": False})
            for name, values in metrics["per_class"].items():
                run.summary[f"val_recall_{name}"] = values["recall"]
            record = {"run_id": run.id, "run_url": run.url, "directory": directory.relative_to(ROOT).as_posix(),
                      "validation": metrics, "config": config, "best_epoch": result["best_epoch"],
                      "test_set_evaluated": False}
            records.append(record)
            write_json(output / "trials.json", records)
        gc.collect()
    wandb.agent(sweep_id, function=trial, entity=entity, project=args.project, count=args.count)
    if not records:
        raise RuntimeError("No sweep trials completed")
    winner = max(records, key=lambda row: row["validation"]["macro_f1"])
    summary = {"sweep_url": sweep_url, "model": args.model, "trials_completed": len(records),
               "selection_metric": "validation_macro_f1", "winner": winner,
               "trials": records, "test_set_evaluated": False}
    if encoder is not None:
        exported = output / "winner"
        export_sweep_winner(encoder, ROOT / winner["directory"], source, exported, winner["config"])
        summary["exported_model"] = (exported / "best.keras").relative_to(ROOT).as_posix()
    else:
        summary["exported_model"] = winner["directory"] + "/best.keras"
    write_json(output / "summary.json", summary)
    print(json.dumps({"sweep_url": sweep_url, "trials_completed": len(records),
                      "winner_macro_f1": winner["validation"]["macro_f1"],
                      "exported_model": summary["exported_model"]}, indent=2))

if __name__ == "__main__":
    main()
