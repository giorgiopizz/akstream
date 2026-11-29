"""akstream._core.rows against the numpy formulations of rows.py: identical outputs on sorted / unsorted, sparse / dense,
empty inputs; comparisons with NaN, -0.0, every dtype, sliced and reordered lists."""
import awkward as ak
import numpy as np
import pytest

from akstream import rows as R

from akstream._core import rows as _rows


def ids(rng, n, hi, sort=True):
    x = rng.choice(hi, size=min(n, hi), replace=False).astype(np.int64)
    return np.sort(x) if sort else x


def np_member(a, b):
    if not len(b):
        return np.zeros(len(a), bool)
    pos = np.searchsorted(b, a)
    pos[pos == len(b)] = len(b) - 1
    return b[pos] == a


def np_union(sets):
    c = np.sort(np.concatenate(sets))
    return np.unique(c)


CASES = [(0, 0), (0, 50), (50, 0), (5, 100000), (100000, 5), (3000, 3000), (40000, 50000), (1, 1)]


@pytest.mark.parametrize("na,nb", CASES)
@pytest.mark.parametrize("sort_a", [True, False])
def test_member_difference_intersect_positions(na, nb, sort_a):
    rng = np.random.default_rng(na * 7 + nb)
    a, b = ids(rng, na, 200000, sort_a), ids(rng, nb, 200000)
    np.testing.assert_array_equal(_rows.member(a, b), np_member(a, b))
    np.testing.assert_array_equal(_rows.difference(a, b), a[~np_member(a, b)])
    np.testing.assert_array_equal(_rows.intersect(a, b), a[np_member(a, b)])
    np.testing.assert_array_equal(_rows.positions(a, b), np.searchsorted(b, a))
    if len(b):
        sub = b[::3]  # a subset of the universe, as the engine uses positions
        np.testing.assert_array_equal(_rows.positions(sub, b), np.searchsorted(b, sub))


@pytest.mark.parametrize("k", [2, 3, 7])
@pytest.mark.parametrize("density", [0.001, 0.05, 0.5])
@pytest.mark.parametrize("sort", [True, False])
def test_union(k, density, sort):
    rng = np.random.default_rng(k)
    hi = 300000
    sets = [ids(rng, int(density * hi), hi, sort) for _ in range(k)]
    sets.append(sets[0][: len(sets[0]) // 2].copy())  # overlaps
    out = _rows.union(sets)
    if out is None:  # unsorted and sparse: rows.py's sort path
        assert not sort
        out = R.union(*sets)
    np.testing.assert_array_equal(out, np_union(sets))
    np.testing.assert_array_equal(R.union(*sets), np_union(sets))


@pytest.mark.parametrize("dtype", ["f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "?"])
def test_values_differ(dtype):
    rng = np.random.default_rng(1)
    a = (rng.integers(0, 3, 5000)).astype(dtype)
    b = a.copy()
    flip = rng.random(5000) < 0.2
    b[flip] = (rng.integers(0, 3, flip.sum())).astype(dtype)
    if dtype in ("f4", "f8"):
        a[:20], b[:20] = np.nan, np.nan
        a[20:40], b[20:40] = np.nan, 1.0
        a[40:60], b[40:60] = -0.0, 0.0
    d = a != b
    if dtype in ("f4", "f8"):
        d &= ~(np.isnan(a) & np.isnan(b))
    np.testing.assert_array_equal(_rows.values_differ(a, b), d)
    np.testing.assert_array_equal(R.row_differs(a, b), d)


def jagged(rng, n, dtype="f4"):
    counts = rng.poisson(2.5, n)
    return ak.unflatten(rng.integers(0, 4, counts.sum()).astype(dtype), counts)


def reference_list_differs(a, b):
    ca, cb = np.asarray(ak.num(a)), np.asarray(ak.num(b))
    out = ca != cb
    for i in np.flatnonzero(~out):
        x, y = np.asarray(a[i]), np.asarray(b[i])
        d = x != y
        if x.dtype.kind == "f":
            d &= ~(np.isnan(x) & np.isnan(y))
        out[i] = d.any()
    return out


LAYOUTS = {"offsets": lambda x: x, "sliced": lambda x: x[13:1700], "listarray": lambda x: x[np.arange(len(x))[::-1]]}


@pytest.mark.parametrize("la", LAYOUTS)
@pytest.mark.parametrize("lb", LAYOUTS)
@pytest.mark.parametrize("dtype", ["f4", "i8", "?"])
def test_list_differs(la, lb, dtype):
    rng = np.random.default_rng(4)
    base = jagged(rng, 2000, dtype)
    other = ak.where(ak.unflatten(rng.random(int(ak.sum(ak.num(base)))) < 0.1, ak.num(base)),
                     ak.values_astype(1 - base if dtype == "?" else base + 1, dtype), base)
    other = ak.concatenate([other[:1000], jagged(rng, 1000, dtype)])  # other numbers of objects
    if dtype == "f4":
        base = ak.where(base == 3, np.float32(np.nan), base)
        other = ak.where(other == 3, np.float32(np.nan), other)
    a, b = LAYOUTS[la](base), LAYOUTS[lb](other)
    if len(a) != len(b):
        b = LAYOUTS[la](other)
    np.testing.assert_array_equal(R.row_differs(a, b), reference_list_differs(a, b))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_masked_list_differs(layout):
    rng = np.random.default_rng(6)
    x = jagged(rng, 2000)
    n = int(ak.sum(ak.num(x)))
    counts = ak.num(x)
    y = ak.where(ak.unflatten(rng.random(n) < 0.1, counts), x + 1, x)
    ma = ak.unflatten(rng.random(n) < 0.6, counts)
    mb = ak.where(ak.unflatten(rng.random(n) < 0.05, counts), ~ma, ma)
    xa, xb, ma, mb = (LAYOUTS[layout](v) for v in (x, y, ma, mb))
    got = R.masked_row_differs(xa, xb, ma, mb)
    np.testing.assert_array_equal(got, reference_list_differs(xa[ma], xb[mb]) | ak.to_numpy(ak.any(ma != mb, axis=1)))
