import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "evaluation" / "results"


def save(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def scores(tp, fp, fn, tn) -> dict:
    tp, fp, fn, tn = (int(x) for x in (tp, fp, fn, tn))
    return {"precision": round(tp / (tp + fp), 3), "recall": round(tp / (tp + fn), 3), "f1": round(2 * tp / (2 * tp + fp + fn), 3),
            "iou": round(tp / (tp + fp + fn), 3), "accuracy": round((tp + tn) / (tp + fp + fn + tn), 3), "pixels": tp + fp + fn + tn}
