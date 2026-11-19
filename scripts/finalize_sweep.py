"""Recover/finalize completed sweep trials without launching or retraining any run."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
import json
import sys
sys.path.insert(0, str(ROOT))
from trashvision.sweeps import load_frozen_cache, export_sweep_winner
from trashvision.training import write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    records = json.loads((output / "trials.json").read_text(encoding="utf-8"))
    info = json.loads((output / "sweep.json").read_text(encoding="utf-8"))
    winner = max(records, key=lambda row: row["validation"]["macro_f1"])
    url = records[0]["run_url"].split("/runs/")[0] + "/sweeps/" + info["id"]
    info["url"] = url
    write_json(output / "sweep.json", info)
    summary_path = output / "summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        model_path = ROOT / previous["exported_model"]
        if (previous["trials_completed"] == len(records) and previous["winner"]["run_id"] == winner["run_id"]
                and model_path.exists() and (model_path.parent / "metrics.json").exists()):
            print(json.dumps({"sweep_url": url, "trials": len(records), "already_finalized": True,
                              "exported_model": previous["exported_model"]}, indent=2))
            return
    if info["model"] != "custom_cnn":
        identity = json.loads((output / "feature_identity.json").read_text(encoding="utf-8"))
        source = ROOT / identity["source"]
        _, encoder, _, _ = load_frozen_cache(source, info["model"])
        destination = output / "verified-winner"
        if destination.exists() and not (destination / "metrics.json").exists():
            import uuid
            destination = output / ("verified-winner-" + uuid.uuid4().hex[:8])
        if not (destination / "metrics.json").exists():
            export_sweep_winner(encoder, ROOT / winner["directory"], source, destination, winner["config"])
        exported = (destination / "best.keras").relative_to(ROOT).as_posix()
    else:
        exported = winner["directory"] + "/best.keras"
    summary = {"sweep_url": url, "model": info["model"], "trials_completed": len(records),
               "selection_metric": "validation_macro_f1", "winner": winner, "trials": records,
               "exported_model": exported, "test_set_evaluated": False}
    write_json(output / "summary.json", summary)
    print(json.dumps({"sweep_url": url, "trials": len(records),
                      "best_macro_f1": winner["validation"]["macro_f1"], "exported_model": exported}, indent=2))

if __name__ == "__main__":
    main()
