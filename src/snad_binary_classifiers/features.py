from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def model_parser(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("oids", type=Path, help="Binary uint64 object IDs")
    parser.add_argument("features", type=Path, help="Row-major float32 feature matrix")
    parser.add_argument("names", type=Path, help="Feature names in column order")
    parser.add_argument("model", type=Path, help="ONNX model path")
    return parser


def load_features(oids, features):
    ids = np.memmap(oids, mode="r", dtype=np.uint64)
    values = np.memmap(features, mode="r", dtype=np.float32)
    return ids, values.reshape(len(ids), -1)


def read_inputs(args):
    names = args.names.read_text().split()
    ids, values = load_features(args.oids, args.features)
    if len(names) != values.shape[1]:
        raise ValueError(f"Got {len(names)} names for {values.shape[1]} feature columns")
    return ids, values, names
