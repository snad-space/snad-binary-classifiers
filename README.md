# SNAD binary classifiers

Two random forests for [ZTF DR23 light-curve features](https://snad.space/features/).
The real–bogus classifier (RB) scores whether a signal is real. The supernova
classifier (SN) scores whether an object is a supernova.

Install from the repository root with Python 3.10 or later.

```sh
python -m pip install .
snad-run-rb oids.dat features.dat features.name rb_clf_V2/models/RBclf_dr23.onnx rb.dat
snad-run-sn oids.dat features.dat features.name sn_clf/models/SNclf_dr23.onnx sn.dat
```

[Try one object from the repository](docs/tutorial.rst) or
[update labels, replace features and train a model](docs/how-to.rst).
See the [command reference](docs/reference.rst) and [training samples](docs/training.rst).

## Research materials

- [RB](rb_clf_V2/) and [SN](sn_clf/) contain the published models, notebooks and results.
  The SN analysis is described in [Semenikhin et al. (2026)](https://doi.org/10.1016/j.ascom.2026.101126).
- [ZTF field maps](ztf_field_map/) and the [TNS submission bot](TNS_submit/) are separate projects in this repository.

## Development

```sh
python -m pip install -e '.[test,analysis]' -r docs/requirements.txt
python -m pytest
ruff check
ruff format --check
python -m sphinx -W -b html docs docs/_build/html
```
