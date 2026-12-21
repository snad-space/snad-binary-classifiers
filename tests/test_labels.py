import numpy as np
import pytest

from snad_binary_classifiers.labels import rb_labels, rb_sample, read_akb, read_bts, sn_sample


def test_installed_catalogues(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert len(rb_labels(read_akb())) == 7275
    assert len(read_bts()) == 674


def test_rb_exclusions_and_oid_order():
    akb = {
        1: {"Galaxy"},
        2: {"Galaxy", "artefact"},
        3: {"VAR", "uncertain"},
        4: {"Galaxy", "SN"},
        5: {"artefact", "uncertain", "ghost"},
        6: {"STAR", "artefact"},
        7: {"Comet"},
        8: {"Asteroid"},
    }
    rows, labels = rb_sample(np.array([4, 1, 0, 3, 5, 6, 2, 8, 7], dtype=np.uint64), akb)
    np.testing.assert_array_equal(rows, [0, 6])
    np.testing.assert_array_equal(labels, [1, 0])


def test_sn_sample_keeps_bts_and_excludes_known_objects_from_field():
    akb = {1: {"SN"}, 2: {"SNIa"}, 3: {"artefact"}, 4: {"VAR"}, 5: {"STAR"}}
    oids = np.arange(1, 12_001, dtype=np.uint64)
    rows, labels = sn_sample(oids, akb, {1, 4, 6})
    assert set(oids[rows[labels == 1]]) == {1, 4, 6}
    negatives = set(oids[rows[labels == 0]])
    assert negatives & set(range(1, 7)) == {3}
    assert len(negatives) == 10_001
    np.testing.assert_array_equal(rows, sn_sample(oids, akb, {1, 4, 6})[0])


def test_too_few_field_objects():
    with pytest.raises(ValueError, match="10,000"):
        sn_sample(np.arange(10_000), {}, {1})
