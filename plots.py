from experiment_log import read_table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from train import OUT

cv = read_table("cv")
test = read_table("predictions")
fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
knn = cv[(cv.inputs == 13) & cv.model.str.startswith("KNN")].copy()
knn["K"] = knn.model.str.split("-").str[1].astype(int)
for scaled, part in knn.sort_values("K").groupby("scaled"):
    axes[0, 0].plot(part.K, part.val_f1, "o-", label="Scaled" if scaled else "Raw")
    if scaled:
        axes[0, 1].plot(part.K, part.train_f1, "o-", label="Training")
        axes[0, 1].plot(part.K, part.val_f1, "o-", label="Validation")
for ax, title in zip(axes[0], ["KNN validation", "Scaled KNN fit"]):
    ax.set(title=title, xlabel="K", ylabel="Mean F1", xscale="log", ylim=(0, 1))
    ax.set_xticks([1, 5, 11, 31, 101], labels=["1","5","11","31","101"])
    ax.legend()
    ax.grid(alpha=.2)
ConfusionMatrixDisplay.from_predictions(test.actual, test.predicted, ax=axes[1,0],
                                         cmap="Blues", colorbar=False)
axes[1,0].set_title("Holdout decisions")
RocCurveDisplay.from_predictions(test.actual, test.score, ax=axes[1,1], name="Holdout")
fig.savefig(OUT / "performance.png", dpi=160)
