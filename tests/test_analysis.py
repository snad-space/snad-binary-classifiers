from io import BytesIO

import numpy as np
import pytest

from snad_binary_classifiers import images
from snad_binary_classifiers.leaves import lowest_accuracy_leaf


def test_leaf_accuracy():
    IsolationForest = pytest.importorskip("coniferest.isoforest").IsolationForest
    x = np.arange(128, dtype=np.float32).reshape(-1, 2)
    forest = IsolationForest(n_trees=5, n_subsamples=16, random_seed=42).fit(x)
    labels = (x[:, 0] < 64).astype(int)
    accuracy, tree, node, depth, leaf = lowest_accuracy_leaf(forest, x, labels)
    leaves = forest.apply(x)
    expected = min(
        np.mean((column == value) == labels) for column in leaves.T for value in np.unique(column)
    )
    assert accuracy == expected
    hits = leaves[:, tree] == leaf
    paths, offsets = forest.decision_path(x[hits])
    path = paths[:, offsets[tree] : offsets[tree + 1]]
    assert path[:, [node]].nnz == hits.sum()
    assert path.nnz == hits.sum() * (depth + 1)


def test_light_curve_download(monkeypatch, tmp_path):
    png = b"\x89PNG\r\n\x1a\n"
    monkeypatch.setattr(images, "urlopen", lambda url, timeout: BytesIO(png))
    images.download_image(123, tmp_path)
    assert (tmp_path / "123.png").read_bytes() == png
