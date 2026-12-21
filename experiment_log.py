from pathlib import Path
from io import StringIO
import pandas as pd

LOG = Path(__file__).resolve().parent / "results" / "experiment_log.txt"
SECTIONS = ("evaluation", "costs", "knn_check", "cv", "predictions", "oof", "split")


def save_run(summary, tables):
    parts = ["=== RUN ===", summary.strip()]
    for name in SECTIONS:
        value = tables[name]
        text = value if isinstance(value, str) else value.to_csv(index=False, lineterminator="\n")
        parts.extend([f"--- {name} ---", text.strip()])
    with LOG.open("a", encoding="utf-8") as file:
        file.write("\n\n".join(parts) + "\n\n")


def read_table(name):
    latest = LOG.read_text(encoding="utf-8").rsplit("=== RUN ===", 1)[-1]
    data = latest.split(f"--- {name} ---\n", 1)[1].strip().split("\n\n", 1)[0]
    return pd.read_csv(StringIO(data))
