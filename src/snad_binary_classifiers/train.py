import json
from pathlib import Path

import numpy as np
from onnx.helper import set_model_props
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from .features import model_parser, read_inputs
from .labels import AKB, BTS, rb_sample, read_akb, read_bts, sn_sample


def save_model(model, names, path):
    inputs = [("float_input", FloatTensorType([None, len(names)]))]
    # Match the archived models’ IR version (10), supported on Python 3.10.
    onnx = convert_sklearn(model, initial_types=inputs, target_opset=21)
    set_model_props(onnx, {"feature_names": json.dumps(names)})
    path.write_bytes(onnx.SerializeToString())


def train(model, cv, features, labels):
    if np.bincount(labels, minlength=2).min() < cv.n_splits:
        raise ValueError("Need at least five matched objects in each class for validation")
    metrics = ("accuracy", "roc_auc", "f1")
    scores = cross_validate(
        model,
        features,
        labels,
        cv=cv,
        scoring=metrics,
        return_estimator=True,
        error_score="raise",
    )
    for metric in metrics:
        values = scores[f"test_{metric}"]
        print(f"{metric} = {values.mean():.3f} ± {values.std():.3f}")
    if scores["test_accuracy"].mean() <= 0.7:
        raise ValueError("Mean accuracy must exceed 0.7")
    # Both original training scripts export the estimator from the first split.
    return scores["estimator"][0]


def training_parser(description):
    parser = model_parser(description)
    parser.add_argument("--akb", type=Path, default=AKB, help="AKB JSON export")
    return parser


def train_rb():
    args = training_parser("Train the ZTF real–bogus classifier").parse_args()
    oids, features, names = read_inputs(args)
    rows, labels = rb_sample(oids, read_akb(args.akb))
    model = RandomForestClassifier(max_depth=18, n_estimators=831, random_state=42)
    cv = KFold(shuffle=True, random_state=42)
    save_model(train(model, cv, features[rows], labels), names, args.model)


def train_sn():
    parser = training_parser("Train the ZTF supernova classifier")
    parser.add_argument(
        "--bts",
        type=Path,
        default=BTS,
        help="Vetted supernova CSV with an OID column",
    )
    args = parser.parse_args()
    oids, features, names = read_inputs(args)
    rows, labels = sn_sample(oids, read_akb(args.akb), read_bts(args.bts))
    model = RandomForestClassifier(class_weight={0: 1, 1: 1000}, random_state=42)
    cv = StratifiedKFold(shuffle=True, random_state=42)
    save_model(train(model, cv, features[rows], labels), names, args.model)
