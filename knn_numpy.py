import numpy as np


def predict_scores(train, labels, query, k=5):
    if not 1 <= k <= len(train):
        raise ValueError("Invalid k")
    scores = []
    for row in query:
        differences = train - row
        squared_distances = np.sum(differences ** 2, axis=1)
        nearest = np.argsort(squared_distances, kind="stable")[:k]
        neighbor_labels = labels[nearest]
        scores.append(neighbor_labels.mean())
    return np.array(scores)
