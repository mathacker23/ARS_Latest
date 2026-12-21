# ARS_Latest

Code and data for raga-sequence analysis and reconstruction experiments.

## Repository contents

- `ars_prep.py` contains utilities for pitch-track processing, tonic estimation, svara quantization, and sequence preparation.
- `ars_eval.py` contains Markov sequence models, constrained reconstruction, masking, and evaluation utilities.
- `experiments/` contains reproduction and analysis scripts. See [`experiments/README.md`](experiments/README.md) for experiment commands and outputs.
- `corpora/` contains corpus summaries and validation tables.
- `data/` contains the Carnatic Varnam, CompMusic raga, Saraga Carnatic, and Saraga Hindustani datasets.

## Setup

Use Python 3 and install the dependencies from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The experiment scripts and their inputs are described in `experiments/README.md`.

## License

The project code is provided under the MIT License; see [`LICENSE`](LICENSE). Third-party datasets and recordings may have separate licenses and terms. Check the original source terms before reusing those materials.