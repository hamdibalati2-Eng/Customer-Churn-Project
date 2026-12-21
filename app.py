import math
import webbrowser

import joblib
import pandas as pd
from flask import Flask, render_template, request

from experiment_log import read_table
from train import OUT, score

app = Flask(__name__)
bundle = joblib.load(OUT / "model.joblib")
winner = bundle["winner"]
ages = [15, 25, 30, 45, 55]
choices = {"Status": [1, 2], "Complains": [0, 1], "Tariff Plan": [1, 2]}
fields = [
    "Age", "Age Group", "Subscription Length", "Charge Amount",
    "Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers",
    "Call Failure", "Complains", "Tariff Plan", "Status", "Customer Value"
]


def parse_customer(data):
    record = {}
    for name in fields:
        if name == "Age Group":
            record[name] = ages.index(record["Age"]) + 1
            continue
        raw = data.get(name, "")
        value = float(raw) if name == "Customer Value" else int(raw)
        if not math.isfinite(value) or value < 0 or value > 2**53 - 1:
            raise ValueError(name)
        if name in choices and value not in choices[name]:
            raise ValueError(name)
        if name == "Charge Amount" and value > 10:
            raise ValueError(name)
        record[name] = value
    return record


@app.route("/", methods=["GET", "POST"])
def customer():
    risk = error = None
    if request.method == "POST":
        try:
            record = parse_customer(request.form)
        except (ValueError, OverflowError):
            error = "Complete all fields with valid values."
        else:
            frame = pd.DataFrame([record])[bundle["columns"]]
            risk = float(score(bundle["model"], frame)[0])
    return render_template("index.html", fields=fields, ages=ages, choices=choices,
                           risk=risk, error=error, winner=winner), 400 if error else 200


@app.get("/performance")
def performance():
    results = read_table("evaluation").set_index("scenario")
    c = results.loc["clean"]
    metrics = {"Accuracy": (c.TN + c.TP) / (c.TN + c.TP + c.FP + c.FN),
               "Precision": c.precision, "Recall": c.recall, "F1-score": c.f1, "ROC-AUC": c.auc}
    cv = read_table("cv").sort_values(["cost", "auc"], ascending=[True, False])
    best = cv.loc[~cv.model.str.split("-").str[0].duplicated(),
                  ["model", "inputs", "scaled", "precision", "recall", "f1", "auc", "cost"]]
    return render_template("index.html", metrics=metrics, winner=winner,
                           matrix=[[int(c.TN), int(c.FP)], [int(c.FN), int(c.TP)]],
                           comparison=best.round(3).to_html(index=False, border=0),
                           scenarios=results.f1.items())


if __name__ == "__main__":
    from werkzeug.serving import make_server
    server = make_server("127.0.0.1", 5000, app)
    print("Open http://127.0.0.1:5000", flush=True)
    webbrowser.open("http://127.0.0.1:5000")
    server.serve_forever()
