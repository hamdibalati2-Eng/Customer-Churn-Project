from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app import app as flask_app, fields, parse_customer

from experiment_log import read_table
from train import CSV, OUT, score


split = pd.read_csv(CSV.parent / "split.csv")

pd.testing.assert_frame_equal(
    split,
    read_table("split")
)

assert split.groupby("group").fold.nunique().max() == 1

assert sorted(split.row) == list(range(3150))


pred = read_table("predictions")

assert set(pred.row) == set(
    split.loc[split.fold == -1, "row"]
)

assert not set(pred.row) & set(read_table("oof").row)


df = pd.read_csv(CSV)

df.columns = [
    " ".join(c.split()) for c in df
]


bundle = joblib.load(OUT / "model.joblib")


scores = score(
    bundle["model"],
    df.iloc[pred.row][bundle["columns"]]
)


np.testing.assert_allclose(
    scores,
    pred.score,
    atol=1e-12
)


np.testing.assert_array_equal(
    scores >= bundle["winner"]["threshold"],
    pred.predicted
)


assert set(
    read_table("cv").model.str.split("-").str[0]
) == {
    "Baseline",
    "NB",
    "KNN",
    "LR",
    "SVM",
    "Tree",
    "Forest"
}


flask_app.testing = True
client = flask_app.test_client()
performance = client.get("/performance")
assert performance.status_code == 200
clean = read_table("evaluation").set_index("scenario").loc["clean"]
for metric in ("precision", "recall", "f1", "auc"):
    assert f"{clean[metric]:.3f}" in performance.text
assert client.post("/", data={"Status": "2"}).status_code == 400
for _, expected in pred.groupby("predicted").head(2).iterrows():
    row = df.loc[int(expected.row)]
    data = {k: str(int(row[k])) for k in fields if k != "Age Group"}
    data["Customer Value"] = str(row["Customer Value"])
    assert parse_customer(data)["Age Group"] == row["Age Group"]
    response = client.post("/", data=data)
    assert response.status_code == 200
    assert f"Churn score: {expected.score:.4f}" in response.text
    assert f"Churn: {int(expected.predicted)}" in response.text
    assert client.post("/", data={**data, "Charge Amount": "11"}).status_code == 400
    reset = client.get("/")
    assert reset.status_code == 200 and "checked" not in reset.text
    assert "Churn score:" not in reset.text and " selected" not in reset.text
print("Flask checks passed.")
