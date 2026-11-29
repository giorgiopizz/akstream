"""aks.apply(trace=True): the function runs as lazy akstream operations when it can, else as the opaque call; the
results are the same."""
import awkward as ak
import numpy as np

import akstream as aks
from akstream.graph import Call


def events(n=3000, seed=2):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(3, n)
    pt = ak.unflatten(rng.exponential(40, counts.sum()).astype(np.float32), counts)
    eta = ak.unflatten(rng.normal(0, 2, counts.sum()).astype(np.float32), counts)
    return {"Jet_pt": pt, "Jet_eta": eta, "Jet_pt_up": pt * 1.05, "Jet_pt_down": pt * 0.95, "w": rng.random(n)}


def leading_pair(pt, eta):
    i1, i2 = ak.unzip(ak.argcombinations(pt, 2, axis=1))
    deta = np.abs(ak.to_numpy(ak.flatten(eta[i1] - eta[i2])))
    cand = ak.unflatten(np.where(deta > 1, deta, np.float32(-1)), ak.num(i1, axis=1))
    best = ak.argmax(cand, axis=1, keepdims=True)
    found = ak.to_numpy(ak.fill_none(ak.firsts(cand[best]), -1.0)) > 0
    idx = np.where(found, ak.to_numpy(ak.fill_none(ak.firsts(i1[best]), -1)), -1)
    local = ak.local_index(pt, axis=1)
    return {"found": found, "pt1": np.where(found, ak.to_numpy(ak.fill_none(ak.firsts(pt[local == idx]), 0.0)), 0.0)}


def branchy(pt, eta):
    if np.any(ak.num(pt, axis=1) > 100):  # a Python branch on values: cannot be traced
        return {"pt1": ak.to_numpy(ak.fill_none(ak.firsts(pt), 0.0))}
    return {"pt1": ak.to_numpy(ak.fill_none(ak.firsts(pt), 0.0))}


def book(fn, trace):
    df = aks.from_arrays(events(), step=1000)
    df.vary(["Jet_pt"], up=["Jet_pt_up"], down=["Jet_pt_down"], name="jes")
    out = aks.apply(fn, df.Jet.pt, df.Jet.eta, trace=trace)
    df["pt1"] = out["pt1"]
    h = aks.varied(df.hist("pt1", bins=20, range=(0, 200), weight="w"))
    return out, h


def test_traced_equals_opaque():
    out_t, h_t = book(leading_pair, True)
    out_o, h_o = book(leading_pair, False)
    assert out_o.node.fn is leading_pair  # opaque: one call of the user function
    assert out_t.node.fn is not leading_pair  # traced: a graph
    (rt,), (ro,) = aks.compute(h_t, exact=True), aks.compute(h_o, exact=True)
    assert set(rt) == set(ro) == {"nominal", "jes:up", "jes:down"}
    for k in rt:
        assert np.array_equal(rt[k].values(), ro[k].values()) and np.array_equal(rt[k].variances(), ro[k].variances())
    (rt,), (ro,) = aks.compute(h_t), aks.compute(h_o)  # sparse variations: the same up to the order of the corrections
    for k in rt:
        np.testing.assert_allclose(rt[k].values(), ro[k].values(), rtol=1e-12)


def test_untraceable_falls_back():
    out, h = book(branchy, True)
    assert isinstance(out.node, Call) and out.node.fn is branchy
    (r,) = aks.compute(h)
    assert r["nominal"].sum().value > 0


def test_trace_on_by_default():
    out, _ = book(leading_pair, None)  # traced unless AKSTREAM_TRACE=0
    assert (out.node.fn is not leading_pair) == aks.TRACE
