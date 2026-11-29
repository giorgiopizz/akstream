"""jagged.py's awkward functions (ak.firsts, argmax, argcombinations, fill_none, ...) and x[argmax(keepdims=True)]
against awkward itself: the same form (layout classes, dtypes, parameters) and the same values bit for bit."""
import struct

import awkward as ak
import numpy as np
import pytest

from akstream import jagged


def sample(n=400, seed=0, dtype=np.float32, specials=True):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(2.5, n)
    if dtype in (np.float32, np.float64):
        values = rng.normal(30, 20, counts.sum()).astype(dtype)
        values[rng.random(len(values)) < 0.1] = values[0]  # ties
        if specials:
            values[rng.random(len(values)) < 0.03] = np.nan
            values[rng.random(len(values)) < 0.03] = -0.0
            values[rng.random(len(values)) < 0.03] = 0.0
    else:
        values = rng.integers(-5, 6, counts.sum()).astype(dtype) if np.dtype(dtype).kind == "i" else \
            rng.integers(0, 6, counts.sum()).astype(dtype)
    return ak.unflatten(values, counts)


LAYOUTS = {"offsets": lambda x: x, "sliced": lambda x: x[17:333], "listarray": lambda x: x[np.arange(len(x))[::-1]],
           "empty": lambda x: x[:0], "one": lambda x: x[5:6]}


def bits(v):
    if isinstance(v, list):
        return [bits(e) for e in v]
    if isinstance(v, tuple):
        return tuple(bits(e) for e in v)
    if isinstance(v, dict):
        return {k: bits(e) for k, e in v.items()}
    if isinstance(v, float):
        return ("f", struct.pack("<d", v))
    return v


def form(a):
    def strip(d):
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if k != "form_key"}
        if isinstance(d, list):
            return [strip(v) for v in d]
        return d
    return strip(a.layout.form.to_dict())


def same(fast, expected):
    assert fast is not None, "the fast path did not apply"
    assert form(fast) == form(expected), (form(fast), form(expected))
    assert bits(fast.to_list()) == bits(expected.to_list())


@pytest.mark.parametrize("layout", LAYOUTS)
def test_flatten_local_index_firsts(layout):
    x = LAYOUTS[layout](sample())
    same(jagged.flatten(x), ak.flatten(x))
    same(jagged.flatten(x, axis=1), ak.flatten(x, axis=1))
    same(jagged.local_index(x, axis=1), ak.local_index(x, axis=1))
    same(jagged.local_index(x), ak.local_index(x))
    same(jagged.firsts(x), ak.firsts(x))
    same(jagged.firsts(x, axis=-1), ak.firsts(x, axis=-1))
    assert jagged.flatten(x, axis=None) is None and jagged.firsts(x, axis=0) is None
    assert jagged.local_index(x, axis=0) is None


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.int32, np.uint8, np.int16])
@pytest.mark.parametrize("keepdims", [True, False])
def test_argmax_argmin(layout, dtype, keepdims):
    x = LAYOUTS[layout](sample(dtype=dtype))
    same(jagged.argmax(x, axis=1, keepdims=keepdims), ak.argmax(x, axis=1, keepdims=keepdims))
    same(jagged.argmin(x, axis=1, keepdims=keepdims), ak.argmin(x, axis=1, keepdims=keepdims))
    same(jagged.argmax(x, axis=-1, keepdims=keepdims), ak.argmax(x, axis=-1, keepdims=keepdims))
    assert jagged.argmax(x) is None and jagged.argmax(x, axis=0) is None
    assert jagged.argmax(x, axis=1, mask_identity=False) is None


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.int32, np.uint8, np.int16, np.uint64, np.int8])
def test_argsort(layout, dtype):
    """ties in their order, NaN first, -0.0 / 0.0 as ties; rows longer than the insertion-sort cut too."""
    x = LAYOUTS[layout](sample(dtype=dtype))
    for asc in (True, False):
        same(jagged.argsort(x, axis=1, ascending=asc), ak.argsort(x, axis=1, ascending=asc))
        same(jagged.argsort(x, ascending=asc, stable=True), ak.argsort(x, ascending=asc, stable=True))
    big = ak.concatenate([x, ak.unflatten(ak.flatten(sample(n=200, seed=3, dtype=dtype))[:400], [100, 300])])
    for asc in (True, False):
        same(jagged.argsort(big, axis=-1, ascending=asc), ak.argsort(big, axis=-1, ascending=asc))
    assert jagged.argsort(x, stable=False) is None and jagged.argsort(x, axis=0) is None


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.int32, np.uint8, np.int16, np.uint32, np.bool_])
def test_sum_any_all_num(layout, dtype):
    """per-row reductions: awkward's result types (float32 summed in float32, integers in int64 / uint64, booleans
    counted), values bit for bit (sequential sums, NaN propagated, -0.0)."""
    if dtype == np.bool_:
        x = LAYOUTS[layout](sample(dtype=np.int32) > 0)
    else:
        x = LAYOUTS[layout](sample(dtype=dtype))
    for axis in (1, -1):
        same(jagged.sum_(x, axis=axis), ak.sum(x, axis=axis))
        same(jagged.any_(x, axis=axis), ak.any(x, axis=axis))
        same(jagged.all_(x, axis=axis), ak.all(x, axis=axis))
    same(jagged.num(x), ak.num(x))
    same(jagged.num(x, axis=1), ak.num(x, axis=1))
    assert jagged.sum_(x, axis=None) is None and jagged.sum_(x, axis=1, keepdims=True) is None
    assert jagged.sum_(x, axis=1, mask_identity=True) is None and jagged.num(x, axis=0) is None


def test_argmax_nan_rule():
    x = ak.Array([[np.nan, 1.0, 2.0], [1.0, np.nan, 3.0], [3.0, np.nan], [-0.0, 0.0], [0.0, -0.0], [2.0, 2.0], []])
    same(jagged.argmax(x, axis=1), ak.argmax(x, axis=1))
    same(jagged.argmin(x, axis=1), ak.argmin(x, axis=1))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_argcombinations_unzip(layout):
    x = LAYOUTS[layout](sample())
    fast, expected = jagged.argcombinations(x, 2, axis=1), ak.argcombinations(x, 2, axis=1)
    same(fast, expected)
    for a, b in zip(ak.unzip(fast), ak.unzip(expected)):
        same(a, b)
    assert jagged.argcombinations(x, 3, axis=1) is None
    assert jagged.argcombinations(x, 2, axis=1, replacement=True) is None
    assert jagged.argcombinations(x, 2, axis=1, fields=["a", "b"]) is None


@pytest.mark.parametrize("layout", LAYOUTS)
def test_pick_and_firsts_of_options(layout):
    x = LAYOUTS[layout](sample())
    i = LAYOUTS[layout](sample(seed=1))
    if len(x) != len(i):
        return
    best = ak.argmax(i, axis=1, keepdims=True)
    # positions valid in x where i's row is not longer than x's
    ok = ak.to_numpy(ak.num(i, axis=1) <= ak.num(x, axis=1))
    x, i, best = x[ok], i[ok], best[ok]
    same(jagged.pick(x, best), x[best])
    same(jagged.firsts(x[best]), ak.firsts(x[best]))
    same(jagged.firsts(jagged.pick(x, best)), ak.firsts(x[best]))


def test_pick_out_of_range_falls_back():
    x = ak.Array([[1.0], [2.0, 3.0]])
    best = ak.argmax(ak.Array([[0.0, 5.0], [1.0]]), axis=1, keepdims=True)
    assert jagged.pick(x, best) is None


@pytest.mark.parametrize("values", ["float32", "float64", "int64", "bool"])
@pytest.mark.parametrize("counts_dtype", ["int64", "int32", "uint32"])
def test_unflatten(values, counts_dtype):
    rng = np.random.default_rng(3)
    counts = rng.poisson(2, 200).astype(counts_dtype)
    v = rng.normal(0, 1, int(counts.sum())).astype(values) if values != "bool" else rng.random(int(counts.sum())) > .5
    same(jagged.unflatten(v, counts), ak.unflatten(v, counts))
    same(jagged.unflatten(ak.Array(v), ak.Array(counts)), ak.unflatten(ak.Array(v), ak.Array(counts)))
    assert jagged.unflatten(v[:-1], counts) is None if counts.sum() else True
    same(jagged.unflatten(v[:0], counts[:0]), ak.unflatten(v[:0], counts[:0]))


FILLS = [0.0, -1, -1.0, np.float32(0), np.float64(2.5), np.int32(-3), True, 7]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("value", FILLS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.int32])
def test_fill_none(layout, value, dtype):
    x = LAYOUTS[layout](sample(dtype=dtype))
    for opt in (ak.firsts(x), ak.argmax(x, axis=1), ak.firsts(x[ak.argmax(x, axis=1, keepdims=True)]),
                ak.Array(ak.contents.UnmaskedArray(ak.contents.NumpyArray(np.asarray(ak.flatten(x)))))):
        same(jagged.fill_none(opt, value), ak.fill_none(opt, value))
    assert jagged.fill_none(ak.firsts(x), value, axis=0) is None
    assert jagged.fill_none(x, value) is None  # not an option type
    assert jagged.fill_none(ak.firsts(x), "a") is None


def test_byte_masked_nonbinary_mask():
    content = ak.contents.NumpyArray(np.array([1.0, 2.0, 3.0]))
    opt = ak.Array(ak.contents.ByteMaskedArray(ak.index.Index8(np.array([0, 3, -1], np.int8)), content,
                                               valid_when=False))
    same(jagged.fill_none(opt, 0.0), ak.fill_none(opt, 0.0))


def test_engine_uses_the_fast_paths():
    """the vbf-pair-style chain written with lazy columns gives awkward's values."""
    import akstream as aks
    x = sample(2000, seed=5, specials=False)
    df = aks.from_arrays({"Jet_pt": x, "Jet_eta": sample(2000, seed=5, specials=False) / 10})
    i1, i2 = ak.unzip(ak.argcombinations(df.Jet.pt, 2, axis=1))
    s = df.Jet.eta[i1] - df.Jet.eta[i2]
    cand = ak.unflatten(ak.to_numpy(ak.flatten(s)), ak.num(i1, axis=1))
    best = ak.argmax(cand, axis=1, keepdims=True)
    idx = ak.fill_none(ak.firsts(i1[best]), -1)
    pt1 = ak.fill_none(ak.firsts(df.Jet.pt[ak.local_index(df.Jet.pt, axis=1) == idx]), 0.0)
    df["pt1"] = pt1
    got = df.collect(["pt1"]).value
    e = x / 10
    j1, j2 = ak.unzip(ak.argcombinations(x, 2, axis=1))
    c = ak.unflatten(ak.to_numpy(ak.flatten(e[j1] - e[j2])), ak.num(j1, axis=1))
    ix = ak.fill_none(ak.firsts(j1[ak.argmax(c, axis=1, keepdims=True)]), -1)
    expected = ak.fill_none(ak.firsts(x[ak.local_index(x, axis=1) == ix]), 0.0)
    assert np.array_equal(np.asarray(got["pt1"]), np.asarray(expected))
