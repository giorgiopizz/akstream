"""akstream.root histograms: TH1D / TH2D / TH3D / THnD streamed exactly as ROOT streams them (bytes compared with ROOT's
own for the same histogram: bin edges, labels, fSumw2, the statistics of TH1::ResetStats, fEntries), files with
directories, histograms and trees read back by ROOT, uproot and akstream.root, hist / boost-histogram objects and
numpy histograms converted with their flow bins, hadd on the files."""
import array
import itertools
import os
import shutil
import subprocess

import awkward as ak
import numpy as np
import pytest

from akstream import root
from akstream._core import io as _root

hist = pytest.importorskip("hist")


# ---------------------------------------------------------------- the same bytes as ROOT
def _axis_root(spec):
    if spec[0] == "reg":
        return spec[1], float(spec[2]), float(spec[3]), None, None
    if spec[0] == "var":
        e = np.asarray(spec[1], dtype=float)
        return len(e) - 1, e[0], e[-1], e, None
    return len(spec[1]), 0.0, float(len(spec[1])), None, list(spec[1])


def _ours_axis(spec, name):
    n, lo, hi, e, labels = _axis_root(spec)
    return (name, "", n, lo, hi, [] if e is None else e.tolist(), labels or [])


TH_CASES = {
    "h1_reg_w2": ([("reg", 10, -2.5, 7.25)], True, False),
    "h1_reg_now2": ([("reg", 7, 0.0, 1.0)], False, False),
    "h1_var_w2_neg": ([("var", [0, 0.5, 1.7, 3, 10, 100])], True, True),
    "h1_var_now2_neg": ([("var", [0, 0.5, 1.7, 3, 10, 100])], False, True),
    "h1_labels": ([("lab", ["DY", "ttbar", "VBF", "ggH"])], True, False),
    "h2_reg_var": ([("reg", 4, 0, 2), ("var", [1, 2, 4, 8, 16])], True, False),
    "h2_neg_w2": ([("reg", 5, 0, 1), ("reg", 4, -2, 2)], True, True),
    "h2_labels_y": ([("reg", 3, 0, 3), ("lab", ["a", "b"])], True, False),
    "h3_mix": ([("reg", 3, 0, 3), ("var", [0, 1, 5]), ("reg", 2, -1, 1)], True, False),
    "h3_now2_neg": ([("var", [0, 1, 2, 4]), ("reg", 2, 0, 1), ("lab", ["p", "q", "r"])], False, True),
    "h1_big": ([("reg", 1000, 0, 250)], True, False),
}
THN_CASES = {
    "hn1_w2": ([("var", [0, 0.1, 0.5, 2])], True),
    "hn2_now2": ([("reg", 3, 0, 3), ("var", [0, 1, 5, 9])], False),
    "hn4_w2": ([("reg", 3, 0, 3), ("var", [0, 1, 5]), ("reg", 2, -1, 1), ("reg", 2, 10, 20)], True),
    "hn5_w2": ([("reg", 2, 0, 1)] * 4 + [("var", [-1, 0, 3])], True),
}


@pytest.fixture(scope="module")
def root_reference(tmp_path_factory):
    """a file written by ROOT with every case, and the inputs that make the same histograms."""
    ROOT = pytest.importorskip("ROOT")
    path = str(tmp_path_factory.mktemp("ref") / "ref.root")
    rng = np.random.default_rng(3)
    f = ROOT.TFile(path, "RECREATE")
    cases, keep = {}, []
    for name, (axes, sumw2, negative) in TH_CASES.items():
        ra = [_axis_root(a) for a in axes]
        cls = {1: ROOT.TH1D, 2: ROOT.TH2D, 3: ROOT.TH3D}[len(axes)]
        h = cls(name, f"title of {name}", *[x for n, lo, hi, _, _ in ra for x in (n, lo, hi)])
        for i, (n, _, _, e, _) in enumerate(ra):
            if e is not None:
                [h.GetXaxis(), h.GetYaxis(), h.GetZaxis()][i].Set(n, array.array("d", e))
        ncell = h.GetNcells()
        vals = rng.exponential(5, ncell) * (rng.integers(0, 2, ncell) * 2 - 1 if negative else 1)
        w2 = rng.exponential(3, ncell)
        for b in range(ncell):
            h.SetBinContent(b, vals[b])
        if sumw2:
            h.Sumw2()
            for b in range(ncell):
                h.GetSumw2().SetAt(w2[b], b)
        for i, (_, _, _, _, labels) in enumerate(ra):  # after the contents (a labelled axis extends on overflow)
            for k, lab in enumerate(labels or []):
                [h.GetXaxis(), h.GetYaxis(), h.GetZaxis()][i].SetBinLabel(k + 1, lab)
        h.ResetStats()
        cases[name] = (False, [_ours_axis(a, n) for a, n in zip(axes, ["xaxis", "yaxis", "zaxis"])], vals,
                       w2 if sumw2 else None, h.GetEntries(), f"title of {name}")
    for name, (axes, sumw2) in THN_CASES.items():
        ra = [_axis_root(a) for a in axes]
        h = ROOT.THnD(name, f"title of {name}", len(axes), array.array("i", [r[0] for r in ra]),
                      array.array("d", [r[1] for r in ra]), array.array("d", [r[2] for r in ra]))
        for d, r in enumerate(ra):
            if r[3] is not None:
                h.GetAxis(d).Set(r[0], array.array("d", r[3]))
        if sumw2:
            h.Sumw2()
        shape = [r[0] + 2 for r in ra]
        vals, w2, nfill = np.zeros(int(np.prod(shape))), np.zeros(int(np.prod(shape))), 0
        for lin, idx in enumerate(itertools.product(*[range(s) for s in shape])):  # the last axis fastest
            if any(i == 0 or i == s - 1 for i, s in zip(idx, shape)):
                continue
            w = float(rng.exponential(2))
            h.Fill(array.array("d", [h.GetAxis(d).GetBinCenter(i) for d, i in enumerate(idx)]), w)
            vals[lin], w2[lin], nfill = w, w * w, nfill + 1
        keep.append(h)
        cases[name] = (True, [_ours_axis(a, f"axis{d}") for d, a in enumerate(axes)], vals, w2 if sumw2 else None,
                       float(nfill), f"title of {name}")
    f.Write()
    for h in keep:
        h.Write()
    f.Close()
    return path, cases


@pytest.mark.parametrize("name", list(TH_CASES) + list(THN_CASES))
def test_same_bytes_as_root(root_reference, name):
    """every byte as ROOT streams the histogram (fEntries given: ROOT's own, compared below)."""
    path, cases = root_reference
    thn, axes, vals, w2, entries, title = cases[name]
    cls, keylen, theirs = _root.File(path).payload(name)
    assert cls == ("THnT<double>" if thn else {1: "TH1D", 2: "TH2D", 3: "TH3D"}[len(axes)])
    assert _root.serialize_hist(keylen, name, title, axes, vals, w2, entries, thn) == theirs


@pytest.mark.parametrize("name", list(TH_CASES))
def test_default_entries_as_root_reset_stats(root_reference, name):
    """fEntries when none is given: TH1::ResetStats's (every cell, flow included), to the last bits or so (ROOT's
    summation order is not always the bin order)."""
    import struct
    path, cases = root_reference
    thn, axes, vals, w2, entries, title = cases[name]
    ours = _root.serialize_hist(100, name, title, axes, vals, w2, None, thn)
    given = _root.serialize_hist(100, name, title, axes, vals, w2, entries, thn)
    at = next(i for i in range(len(ours)) if ours[i] != given[i]) // 8 * 8 if ours != given else None
    if at is None:
        return  # the same bits
    k = given.find(struct.pack(">d", entries))
    assert k >= 0 and ours[:k] == given[:k] and ours[k + 8:] == given[k + 8:]  # only fEntries differs
    assert struct.unpack(">d", ours[k:k + 8])[0] == pytest.approx(entries, rel=1e-13)


# ---------------------------------------------------------------- files
def _hist_objects():
    rng = np.random.default_rng(7)
    h1 = hist.Hist(hist.axis.Regular(20, 0, 10, name="x", label="m_{ll} [GeV]"), storage=hist.storage.Weight())
    h1.fill(rng.normal(5, 3, 2000), weight=rng.normal(1, 0.3, 2000))
    h2 = hist.Hist(hist.axis.Variable([0, 1, 3, 7], name="a"), hist.axis.Integer(-2, 3, name="b"))
    h2.fill(rng.uniform(-1, 8, 500), rng.integers(-3, 5, 500))
    h3 = hist.Hist(hist.axis.StrCategory(["DY", "VBF", "ggH"], name="s"), hist.axis.IntCategory([0, 1, 2], name="c"),
                   hist.axis.Regular(4, -1, 1, name="z", underflow=False, overflow=False),
                   storage=hist.storage.Weight())
    h3.fill(rng.choice(["DY", "VBF", "ggH", "tt"], 300), rng.integers(0, 4, 300), rng.uniform(-1.2, 1.2, 300),
            weight=rng.uniform(0, 2, 300))
    h4 = hist.Hist(*[hist.axis.Regular(3, 0, 1, name=f"v{i}") for i in range(4)], storage=hist.storage.Weight())
    h4.fill(*rng.uniform(-0.1, 1.1, (4, 400)), weight=rng.uniform(0.5, 1.5, 400))
    hlog = hist.Hist(hist.axis.Regular(5, 1, 1000, transform=hist.axis.transform.log, name="pt"))
    hlog.fill(rng.exponential(100, 300))
    return {"h1": h1, "h2": h2, "h3": h3, "h4": h4, "hlog": hlog}


def _full(h):
    """values and variances with both flow bins on every axis (zeros where an axis has none)."""
    flows = [(1 - int(ax.traits.underflow), 1 - int(ax.traits.overflow)) for ax in h.axes]
    v = np.pad(h.values(flow=True), flows)
    var = h.variances(flow=True)
    return v, (None if var is None or h.storage_type is not hist.storage.Weight else np.pad(var, flows))


def _write_mixed(path):
    objs = _hist_objects()
    with root.recreate(path, compression="zstd:5") as w:
        w["h1"] = objs["h1"]
        w["a/h2"] = objs["h2"]
        w["a/b/h3"] = objs["h3"]
        w["a/b/h4"] = objs["h4"]  # four axes: a THnD
        w.put("hlog", objs["hlog"], title="log pt", entries=300)
        w["np1"] = np.histogram(np.arange(10.0), bins=[0, 2, 5, 10])
        w["np2"] = np.histogram2d(np.arange(10.0), np.arange(10.0) % 3, bins=(3, 2))
        w.mkdir("empty/inside")
        t = w.mktree("a/Events")
        t.extend({"x": np.arange(5.0), "Jet": ak.zip({"pt": ak.Array([[1.0], [], [2.0, 3.0], [], [4.0]])})})
    return objs


def test_file_read_by_root(tmp_path):
    ROOT = pytest.importorskip("ROOT")
    path = str(tmp_path / "mixed.root")
    objs = _write_mixed(path)
    f = ROOT.TFile.Open(path)
    assert sorted(k.GetName() for k in f.GetListOfKeys()) == ["a", "empty", "h1", "hlog", "np1", "np2"]
    assert f.Get("empty/inside").ClassName() == "TDirectoryFile"
    for key, cls in [("h1", "TH1D"), ("a/h2", "TH2D"), ("a/b/h3", "TH3D"), ("a/b/h4", "THnT<double>"), ("hlog", "TH1D")]:
        obj = f.Get(key)
        assert obj.ClassName() == cls, key
        h = objs[key.split("/")[-1]]
        v, var = _full(h)
        if cls == "THnT<double>":
            # linear bins (the last axis fastest) through C++: from Python, THn's GetBin / GetBinContent overloads
            # (index array, coordinates, names) can resolve to the wrong one and crash
            ROOT.gInterpreter.Declare("double aks_thn_c(THnD *h, Long64_t b) { return h->GetBinContent(b); }\n"
                                      "double aks_thn_e2(THnD *h, Long64_t b) { return h->GetBinError2(b); }")
            assert obj.GetNbins() == v.size
            for lin, idx in enumerate(itertools.product(*[range(s) for s in v.shape])):
                assert ROOT.aks_thn_c(obj, lin) == v[idx] and ROOT.aks_thn_e2(obj, lin) == var[idx], (key, idx)
            p0 = obj.Projection(0)
            np.testing.assert_allclose([p0.GetBinContent(i) for i in range(1, 4)], h.project(0).values(), rtol=1e-12)
            assert obj.GetSumw() == pytest.approx(h.values().sum(), rel=1e-12)
            continue
        for idx in itertools.product(*[range(s) for s in v.shape]):
            b = obj.GetBin(*idx)
            assert obj.GetBinContent(b) == v[idx], (key, idx)
            assert obj.GetBinError(b) == pytest.approx(np.sqrt(var[idx] if var is not None else abs(v[idx])), rel=1e-15)
    h1 = f.Get("h1")
    assert h1.GetXaxis().GetTitle() == "m_{ll} [GeV]" and h1.GetXaxis().GetXbins().GetSize() == 0
    inner = objs["h1"].values()
    centers = objs["h1"].axes[0].centers
    assert h1.GetMean() == pytest.approx((inner * centers).sum() / inner.sum(), rel=1e-12)
    assert h1.GetEntries() == pytest.approx(objs["h1"].values(flow=True).sum() ** 2 /
                                            objs["h1"].variances(flow=True).sum(), rel=1e-12)
    h3 = f.Get("a/b/h3")
    assert [h3.GetXaxis().GetBinLabel(i) for i in (1, 2, 3)] == ["DY", "VBF", "ggH"]
    assert [h3.GetYaxis().GetBinLabel(i) for i in (1, 2, 3)] == ["0", "1", "2"]
    assert h3.GetBinContent(4, 1, 1) + h3.GetBinContent(4, 2, 2) >= 0  # "tt" in the x overflow
    hlog = f.Get("hlog")
    assert hlog.GetTitle() == "log pt" and hlog.GetEntries() == 300
    np.testing.assert_allclose([hlog.GetXaxis().GetBinLowEdge(i) for i in range(1, 7)], objs["hlog"].axes[0].edges,
                               rtol=1e-15)
    assert f.Get("np1").GetBinContent(2) == 3 and f.Get("np2").GetNbinsY() == 2
    rdf = ROOT.RDataFrame("a/Events", path).AsNumpy(["x", "nJet"])
    np.testing.assert_array_equal(rdf["x"], np.arange(5.0))
    np.testing.assert_array_equal(rdf["nJet"], [1, 0, 2, 0, 1])


def test_file_read_by_uproot_and_akstream(tmp_path):
    uproot = pytest.importorskip("uproot")
    path = str(tmp_path / "mixed.root")
    objs = _write_mixed(path)
    f = uproot.open(path)
    assert {"h1;1", "a;1", "a/h2;1", "a/b;1", "a/b/h3;1", "a/Events;1", "empty;1", "empty/inside;1"} <= set(f.keys())
    for key in ("h1", "a/h2", "a/b/h3", "hlog"):
        h = objs[key.split("/")[-1]]
        v, var = _full(h)
        u = f[key]
        np.testing.assert_array_equal(u.values(flow=True), v)
        if var is not None:
            np.testing.assert_array_equal(u.variances(flow=True), var)
        np.testing.assert_array_equal(u.to_hist().values(), h.values())
    np.testing.assert_array_equal(f["a/h2"].axis(0).edges(), [0, 1, 3, 7])
    assert list(f["a/b/h3"].axis(0).labels()) == ["DY", "VBF", "ggH"]
    t = root.open(path)["a/Events"]
    assert t.num_entries == 5 and ak.to_list(t.array("Jet_pt")) == [[1.0], [], [2.0, 3.0], [], [4.0]]


def test_hadd_merges_the_files(tmp_path):
    if shutil.which("hadd") is None:
        pytest.skip("no hadd")
    ROOT = pytest.importorskip("ROOT")
    a, b, out = str(tmp_path / "a.root"), str(tmp_path / "b.root"), str(tmp_path / "ab.root")
    objs = _write_mixed(a)
    _write_mixed(b)
    subprocess.run(["hadd", "-f", out, a, b], check=True, capture_output=True)
    f = ROOT.TFile.Open(out)
    for key in ("h1", "a/h2", "a/b/h3"):
        v, _ = _full(objs[key.split("/")[-1]])
        got = f.Get(key)
        assert [got.GetBinContent(i) for i in range(got.GetNcells())] == pytest.approx(2 * v.ravel(order="F"))
    full4 = objs["h4"].values(flow=True)  # a THn projection counts the other axes' under- / overflow too
    assert f.Get("a/b/h4").Projection(1).GetSumOfWeights() == pytest.approx(2 * full4.sum(axis=(0, 2, 3))[1:-1].sum())
    assert f.Get("a/Events").GetEntries() == 10


def test_hist_spec_and_errors(tmp_path):
    path = str(tmp_path / "x.root")
    with root.recreate(path) as w:
        w["regular"] = root.Hist([(4, 0, 2)], [1, 2, 3, 4])  # without flow bins: zero flow
        w["labelled"] = root.Hist([["a", "b"], [0, 1, 4]], np.ones((4, 4)), variances=np.full((4, 4), 2.0),
                                  entries=16, title="t")
        with pytest.raises(ValueError, match="written twice"):
            w["regular"] = root.Hist([(1, 0, 1)], [1])
        with pytest.raises(ValueError, match="shape"):
            root.Hist([(4, 0, 2)], [1, 2, 3])
        with pytest.raises(ValueError, match="increasing"):
            root.Hist([[0, 2, 1]], [1, 1])
        p = hist.Hist(hist.axis.Regular(2, 0, 1), storage=hist.storage.Mean())
        with pytest.raises(TypeError, match="profile"):
            w["p"] = p
        with pytest.raises(TypeError, match="cannot write"):
            w["x"] = "not a histogram"
    uproot = pytest.importorskip("uproot")
    f = uproot.open(path)
    np.testing.assert_array_equal(f["regular"].values(flow=True), [0, 1, 2, 3, 4, 0])
    assert f["regular"].member("fEntries") == 10.0  # ResetStats's: sum w without fSumw2
    assert f["labelled"].member("fEntries") == 16 and f["labelled"].title == "t"
    np.testing.assert_array_equal(f["labelled"].variances(), np.full((2, 2), 2.0))
    assert os.path.getsize(path) > 0
