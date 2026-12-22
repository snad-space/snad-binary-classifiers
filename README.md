# SNAD binary classifiers
[![Documentation Status](https://readthedocs.org/projects/snad-binary-classifiers/badge/?version=latest)](https://snad-binary-classifiers.readthedocs.io/en/latest/)

Two random forests for [ZTF DR23 light-curve features](https://snad.space/features/).
The real–bogus classifier (RB) scores whether a signal is real. The supernova
classifier (SN) scores whether an object is a supernova.

Install from the repository root with Python 3.10 or later.

```sh
python -m pip install .
```

[Try both models on one object](docs/tutorial.rst) using data in this repository.
To work with your own data, see [scoring and training](docs/how-to.rst),
[command reference](docs/reference.rst) and [training samples](docs/training.rst).

For ZTF DR24, see the [models and feature extractors on Hugging Face](https://huggingface.co/snad-space/ztf-dr24-sn-rb-classifiers).

## Research materials

- [RB](rb_clf_V2/) and [SN](sn_clf/) contain the published models, notebooks and results.
  The SN analysis is described in [Semenikhin et al. (2026)](https://doi.org/10.1016/j.ascom.2026.101126).
- [ZTF field maps](ztf_field_map/) contains notebooks, data and figures used to produce sky maps for the published studies.

<details>
<summary>Development</summary>

```sh
python -m pip install -e '.[test,analysis]' -r docs/requirements.txt
python -m pytest
ruff check
ruff format --check
python -m sphinx -W -b html docs docs/_build/html
```

</details>
