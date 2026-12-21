from datetime import datetime
from experiment_log import save_run
from pathlib import Path
from hashlib import sha256
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from data_understanding import CSV, EXPECTED_HASH
from knn_numpy import predict_scores

SEED = 42
OUT = Path(__file__).resolve().parent / "results"


def fixed_split(groups):
    # Reuse exactly the holdout and validation folds from the original run.
    split = pd.read_csv(CSV.parent / "split.csv").sort_values("row")
    assert np.array_equal(split.row.to_numpy(), np.arange(len(groups)))
    assert np.array_equal(split.group.to_numpy(), groups)
    assert set(split.fold) == {-1, 0, 1, 2, 3, 4}
    assert split.groupby("group").fold.nunique().max() == 1
    assignment = split.fold.to_numpy()
    dev = np.flatnonzero(assignment >= 0)
    test = np.flatnonzero(assignment == -1)
    folds = [(np.flatnonzero(assignment[dev] != i),
              np.flatnonzero(assignment[dev] == i)) for i in range(5)]
    return dev, test, folds, assignment


def experiments():
    yield "Baseline", DummyClassifier(strategy="most_frequent"), False
    yield "NB", GaussianNB(), False
    for k in (1, 5, 11, 31, 101):
        for scaled in (False, True):
            yield f"KNN-{k}", KNeighborsClassifier(k, algorithm="brute"), scaled
    for c in (0.1, 1, 10):
        yield f"LR-{c}", LogisticRegression(C=c, max_iter=2000), True
        for scaled in (False, True):
            yield f"SVM-{c}", SVC(C=c), scaled
    for depth in (1, 3, 6, 10, None):
        yield f"Tree-{depth}", DecisionTreeClassifier(max_depth=depth, random_state=SEED), False
    for depth in (5, 12, None):
        yield f"Forest-{depth}", RandomForestClassifier(
            n_estimators=120, max_depth=depth, random_state=SEED, n_jobs=2), False


def score(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def metrics(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=threshold, accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, scores), TN=tn, FP=fp, FN=fn, TP=tp,
                cost=fp + 5 * fn)


def choose_threshold(y, scores, ratio):
    false_alarm_rate, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    false_positives = false_alarm_rate * (y == 0).sum()
    missed_customers = (1 - recall) * (y == 1).sum()
    costs = false_positives + ratio * missed_customers
    return thresholds[np.argmin(costs.round(8))]


def check_knn(x, y, folds):
    checks = []
    for i, (train_rows, valid_rows) in enumerate(folds):
        scaler = StandardScaler()
        train = scaler.fit_transform(x.iloc[train_rows])
        query = scaler.transform(x.iloc[valid_rows])
        labels = y[train_rows]
        lib = KNeighborsClassifier(5, algorithm="brute").fit(train, labels)
        own = predict_scores(train, labels, query)
        ref = lib.predict_proba(query)[:, 1]
        distances = lib.kneighbors(query, 6)[0]
        ties = np.isclose(distances[:, 4], distances[:, 5])
        mismatch = ~np.isclose(own, ref)
        assert not (mismatch & ~ties).any()
        checks.append(dict(fold=i, n=len(valid_rows), ties=ties.sum(), score_diff=mismatch.sum(),
                           prediction_diff=((own >= 0.5) != lib.predict(query)).sum()))
    return pd.DataFrame(checks)


def scenarios(test, train):
    rng = np.random.default_rng(SEED)
    yield "clean", test.copy()
    yield "missing10", test.mask(rng.random(test.shape) < .10)
    cols = ["Seconds of Use", "Frequency of use", "Frequency of SMS"]
    noisy = test.copy()
    noise = rng.normal(size=(len(test), len(cols))) * train[cols].std().values * .1
    noisy[cols] = (test[cols] + noise).round().clip(lower=0)
    yield "noise", noisy
    shift = test.copy()
    shift[cols] = (test[cols] * .60).round()
    yield "usage_down40", shift
    for col in ("Status", "Customer Value"):
        masked = test.copy()
        masked[col] = np.nan
        yield "missing_" + col, masked


def validate_model(pipe, features, labels, folds, name, scaled):
    # Each customer gets a score from a model that did not train on their group.
    scores = np.zeros(len(labels))
    train_f1 = []
    validation_f1 = []
    default_threshold = 0 if name.startswith("SVM") else 0.5

    for train_rows, valid_rows in folds:
        x_train = features.iloc[train_rows]
        x_valid = features.iloc[valid_rows]
        y_train = labels[train_rows]
        y_valid = labels[valid_rows]

        model = clone(pipe)
        model.fit(x_train, y_train)
        scores[valid_rows] = score(model, x_valid)
        valid_predictions = scores[valid_rows] >= default_threshold
        train_f1.append(f1_score(y_train, model.predict(x_train), zero_division=0))
        validation_f1.append(f1_score(y_valid, valid_predictions, zero_division=0))

    threshold = choose_threshold(labels, scores, 5)
    result = {
        "model": name,
        "scaled": scaled,
        "inputs": features.shape[1],
        "train_f1": np.mean(train_f1),
        "val_f1": np.mean(validation_f1),
        "val_sd": np.std(validation_f1),
    }
    result.update(metrics(labels, scores, threshold))
    return result, scores


def compare_models(dev_features, dev_labels, folds):
    results = []
    best = None
    best_key = None
    for name, estimator, scaled in experiments():
        for subset in (False, True):
            if name == "Baseline" and subset:
                continue
            data = dev_features.drop(columns="Age Group") if subset else dev_features
            pipe = make_pipeline(SimpleImputer(strategy="median"),
                                 StandardScaler() if scaled else "passthrough", estimator)
            row, oof = validate_model(pipe, data, dev_labels, folds, name, scaled)
            results.append(row)
            key = (row["cost"], -row["auc"], row["inputs"])
            if best_key is None or key < best_key:
                best_key = key
                best = pipe, list(data.columns), row, oof
    return pd.DataFrame(results).sort_values("cost"), best


def main():
    OUT.mkdir(exist_ok=True)
    tables = {}
    if sha256(CSV.read_bytes()).hexdigest() != EXPECTED_HASH:
        raise ValueError("CSV changed")
    df = pd.read_csv(CSV)
    df.columns = [" ".join(c.split()) for c in df]
    x = df.drop(columns="Churn")
    y = df.Churn.to_numpy()
    groups = x.groupby(list(x.columns)).ngroup().to_numpy()
    dev, test, folds, assignment = fixed_split(groups)
    assert not set(groups[dev]) & set(groups[test])
    dev_features, dev_labels, dev_groups = x.iloc[dev], y[dev], groups[dev]
    for train_rows, valid_rows in folds:
        assert not set(dev_groups[train_rows]) & set(dev_groups[valid_rows])
    tables["split"] = pd.DataFrame(dict(row=x.index, group=groups, fold=assignment))
    tables["knn_check"] = check_knn(dev_features, dev_labels, folds)
    tables["cv"], best = compare_models(dev_features, dev_labels, folds)
    pipe, cols, winner, scores = best
    sensitivity = []
    for ratio in (1, 2, 5, 10):
        m = metrics(dev_labels, scores, choose_threshold(dev_labels, scores, ratio))
        sensitivity.append(dict(ratio=ratio, threshold=m["threshold"], FP=m["FP"],
                                FN=m["FN"], cost=m["FP"] + ratio * m["FN"]))
    tables["costs"] = pd.DataFrame(sensitivity)
    tables["oof"] = pd.DataFrame(dict(row=dev, actual=dev_labels, score=scores))
    final = pipe.fit(dev_features[cols], dev_labels)
    joblib.dump(dict(model=final, columns=cols, winner=winner), OUT / "model.joblib")
    # Use the holdout only after fixing the model and threshold.
    evaluation = []
    for scenario, frame in scenarios(x.iloc[test][cols], dev_features[cols]):
        s = score(final, frame)
        evaluation.append(dict(scenario=scenario, **metrics(y[test], s, winner["threshold"])))
        if scenario == "clean":
            tables["predictions"] = pd.DataFrame(dict(row=test, actual=y[test], score=s,
                              predicted=(s >= winner["threshold"]).astype(int)))
    table = pd.DataFrame(evaluation)
    tables["evaluation"] = table
    summary = f"{datetime.now().isoformat()} seed={SEED} development={len(dev)} test={len(test)}"
    summary += f"\nWinner: {winner['model']} inputs={len(cols)} scaled={winner['scaled']}"
    save_run(summary, tables)
    print(summary)
    for name in ("cv", "knn_check", "costs", "evaluation"):
        print(name, tables[name].to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
