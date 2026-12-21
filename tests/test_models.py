import json
import subprocess

import numpy as np
import pytest
from onnxruntime import InferenceSession
from sklearn.ensemble import RandomForestClassifier

from snad_binary_classifiers.predict import predict
from snad_binary_classifiers.train import save_model


@pytest.mark.parametrize("kind", ["rb", "sn"])
def test_installed_commands(kind, tmp_path):
    n = 10_040 if kind == "sn" else 80
    ids = np.arange(n, dtype=np.uint64)
    positive = ids < 40
    ids.tofile(tmp_path / "ids")
    positive.astype(np.float32).tofile(tmp_path / "features")
    (tmp_path / "names").write_text("amplitude\n")
    akb = [{"oid": i, "tags": ["SN" if i < 40 else "artefact"]} for i in range(80)]
    options = ["--akb", "akb.json"]
    if kind == "sn":
        akb = akb[:40]
        (tmp_path / "bts.csv").write_text("OID\n" + "\n".join(map(str, range(40))))
        options += ["--bts", "bts.csv"]
    (tmp_path / "akb.json").write_text(json.dumps(akb))
    inputs = ["ids", "features", "names", "model.onnx"]
    subprocess.run([f"snad-train-{kind}", *inputs, *options], cwd=tmp_path, check=True)
    subprocess.run([f"snad-run-{kind}", *inputs, "out.dat", "--concat"], cwd=tmp_path, check=True)
    result = np.fromfile(tmp_path / "out.dat", np.float32).reshape(n, 2)
    np.testing.assert_array_equal(result[:, 0], positive)
    np.testing.assert_allclose(result[:, 1], positive, atol=2e-6)
    assert (tmp_path / "out.name").read_text().split() == ["amplitude", f"{kind.upper()}_clf_proba"]


def test_chunked_onnx_matches_forest(tmp_path):
    x = np.arange(22, dtype=np.float32).reshape(11, 2)
    forest = RandomForestClassifier(n_estimators=7, random_state=42).fit(x, x[:, 0] % 3 == 0)
    model = tmp_path / "model.onnx"
    out = tmp_path / "out.dat"
    names = ["a", "b"]
    save_model(forest, names, model)
    predict(model, x, names, out, concat=False, chunk_size=4)
    np.testing.assert_allclose(
        np.fromfile(out, np.float32), forest.predict_proba(x)[:, 1], atol=1e-6
    )
    with pytest.raises(ValueError, match="column order"):
        predict(model, x, names[::-1], out, concat=False)


def test_failed_chunk_preserves_previous_output(tmp_path, monkeypatch):
    x = np.arange(6, dtype=np.float32).reshape(-1, 1)
    model = tmp_path / "model.onnx"
    forest = RandomForestClassifier(n_estimators=2, random_state=42).fit(x, [0, 1] * 3)
    save_model(forest, ["x"], model)
    out = tmp_path / "out.dat"
    out.write_bytes(b"previous")

    run = InferenceSession.run

    def fail_second(session, outputs, inputs):
        if inputs["float_input"][0, 0] == 2:
            raise RuntimeError("failed chunk")
        return run(session, outputs, inputs)

    monkeypatch.setattr(InferenceSession, "run", fail_second)
    with pytest.raises(RuntimeError, match="failed chunk"):
        predict(model, x, ["x"], out, concat=False, chunk_size=2)
    assert out.read_bytes() == b"previous"


def test_wrong_number_of_columns(tmp_path):
    np.array([3, 5], dtype=np.uint64).tofile(tmp_path / "ids")
    np.ones((2, 3), dtype=np.float32).tofile(tmp_path / "features")
    (tmp_path / "names").write_text("a\nb\n")
    result = subprocess.run(
        ["snad-run-rb", "ids", "features", "names", "missing.onnx", "out.dat"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "2 names for 3 feature columns" in result.stderr
    assert not (tmp_path / "out.dat").exists()
