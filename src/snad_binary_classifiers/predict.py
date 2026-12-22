import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as rt

from .features import model_parser, read_inputs


def predict(model, features, names, output, concat, chunk_size=100_000):
    session = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    entry = session.get_inputs()[0]
    probability = session.get_outputs()[1].name
    if entry.shape[1] != len(names):
        raise ValueError(f"Model expects {entry.shape[1]} features, got {len(names)}")
    expected = session.get_modelmeta().custom_metadata_map.get("feature_names")
    if expected and json.loads(expected) != names:
        raise ValueError("Feature names or column order differ from training")

    # Publish only a complete file. A missing chunk would shift every subsequent OID.
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        with path.open("wb") as file:
            for start in range(0, len(features), chunk_size):
                chunk = features[start : start + chunk_size]
                predictions = session.run([probability], {entry.name: chunk})[0]
                scores = np.fromiter((p[1] for p in predictions), np.float32, count=len(chunk))
                result = np.column_stack((chunk, scores)) if concat else scores
                result.tofile(file)
        path.replace(output)


def run(classifier):
    parser = model_parser(f"Score ZTF objects with the {classifier} classifier")
    parser.add_argument("output", type=Path, help="Output float32 file")
    parser.add_argument("--concat", action="store_true", help="Append scores to the input columns")
    args = parser.parse_args()
    inputs = {args.oids, args.features, args.names, args.model}
    if args.output in inputs or (
        args.concat and args.output.with_suffix(".name") in inputs | {args.output}
    ):
        parser.error("Choose distinct input and output filenames")
    _, features, names = read_inputs(args)
    predict(args.model, features, names, args.output, args.concat)
    if args.concat:
        columns = names + [f"{classifier}_clf_proba"]
        args.output.with_suffix(".name").write_text("\n".join(columns) + "\n")


def run_rb():
    run("RB")


def run_sn():
    run("SN")
