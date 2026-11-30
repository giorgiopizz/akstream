# akstream examples

Runnable scripts, from a first histogram to systematics, several samples and external models. They make their own
NanoAOD-like input files (Z → μμ events with jets, CMS NanoAOD branch names and types, stored jet energy scale
variations; `nanoaod.py`, written with akstream itself) in `--outdir` the first time, so they run anywhere:

    pip install akstream
    cd examples
    python 01_quickstart.py                  # inputs and outputs in ./example_out
    python 03_systematics.py --workers 4     # every example takes --outdir, --events (per input file), --workers

| script | what it shows |
|---|---|
| [`01_quickstart.py`](01_quickstart.py) | read files, select objects (`df["Muon"] = df.Muon[...]`) and events (named filters), 4-vectors, histograms filled in one pass, the cutflow, histograms written to ROOT and read back |
| [`02_objects.py`](02_objects.py) | collections and new fields, the best Z pair (`hep.best_pair`), lepton-jet cleaning (`hep.clean_dr`), VBF jet pairs (`hep.max_mass_pair`), the Collins-Soper angle, plain awkward code on lazy columns, category and 2-d histograms, one entry per jet, `head` / `peek` |
| [`03_systematics.py`](03_systematics.py) | variations from stored branches (jet energy scale), from expressions (muon scale) and of the weight (pileup); varied histograms in one pass; `aks.explain`; `validate=` checks against a full recomputation; histograms in the layout a combine datacard reads |
| [`04_samples.py`](04_samples.py) | simulation normalised to a luminosity (the sum of weights in the same pass), data, a correction for one sample only, subsamples, data / simulation; one frame per sample (Python `if`s on what the sample is) and one frame over every sample (`aks.read_samples`) |
| [`05_eager.py`](05_eager.py) | eager mode for debugging: columns computed as they are defined on the first chunk, errors on the line that causes them, values in `print`, a variation on request, the same code lazily afterwards |
| [`06_snapshot.py`](06_snapshot.py) | selected events to a TTree and to parquet, every variation in one file (`col__jes_up`, `passed__jes_up`), reading the outputs back, `to_awkward` / `to_numpy` / `to_pandas` and `from_arrays` |
| [`07_external.py`](07_external.py) | correctionlib scale factors per object with a systematic, an element-wise kernel, the C math library (`hep.libm`), an ONNX model; how they appear in `aks.explain` (needs correctionlib, onnx, onnxruntime) |
| [`08_remote.py`](08_remote.py) | `root://` (CMS open data, no credentials needed): replicas, a timeout, the strategy for unreadable chunks and their records (needs network access) |

The API reference is [docs/api.md](../docs/api.md).
