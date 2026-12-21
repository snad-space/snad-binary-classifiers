import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .features import load_features
from .labels import rb_sample, read_akb


def lowest_accuracy_leaf(forest, data, labels):
    """Treat membership in each occupied leaf as an artefact prediction."""
    leaves = forest.apply(data)
    # Leaf IDs are global. Each true positive adds one correct classification
    # to the all-negative baseline, and each false positive subtracts one.
    delta = np.bincount(leaves.ravel(), weights=np.repeat(2 * labels - 1, leaves.shape[1]))
    occupied = np.unique(leaves)
    leaf = occupied[delta[occupied].argmin()]
    accuracy = ((labels == 0).sum() + delta[leaf]) / len(labels)
    row, tree = np.argwhere(leaves == leaf)[0]
    paths, offsets = forest.decision_path(data[row : row + 1])
    path = paths[:, offsets[tree] : offsets[tree + 1]].indices
    return accuracy, tree, path[-1], len(path) - 1, leaf


def main():
    parser = ArgumentParser(
        description="Measure isolation forest leaf accuracy on balanced AKB data"
    )
    parser.add_argument("oids", type=Path, help="Binary uint64 object IDs")
    parser.add_argument("features", type=Path, help="Row-major float32 feature matrix")
    parser.add_argument("output", type=Path, help="Output CSV")
    args = parser.parse_args()
    try:
        from coniferest.isoforest import IsolationForest
    except ModuleNotFoundError as e:
        if e.name != "coniferest":
            raise
        parser.error("Install the analysis dependencies with pip install '.[analysis]'")

    oids, features = load_features(args.oids, args.features)
    rows, real = rb_sample(oids, read_akb())
    labels = 1 - real
    count = np.bincount(labels, minlength=2).min()
    if count == 0:
        parser.error("Both AKB classes must be present")
    rng = np.random.RandomState(42)
    selected = np.concatenate(
        [rng.choice(np.flatnonzero(labels == label), count, replace=False) for label in (0, 1)]
    )
    data = features[rows[selected]]
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "random seed",
                "Accuracy score",
                "Node id",
                "Tree id",
                "Node depth",
                "Top-100 anomaly count",
            ]
        )
        for seed in range(1, 101):
            forest = IsolationForest(random_seed=seed, n_trees=1000).fit(features)
            acc, tree, node, depth, leaf = lowest_accuracy_leaf(forest, data, labels[selected])
            scores = forest.score_samples(features[:10_000_000])
            top = features[np.argsort(scores)[:100]]
            hits = (forest.apply(top)[:, tree] == leaf).sum()
            writer.writerow([seed, acc, node, tree, depth, hits])
