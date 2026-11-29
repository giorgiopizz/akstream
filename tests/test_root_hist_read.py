"""akstream.root reading histograms: File[name] -> Hist (TH1 / TH2 / TH3 of every content type, THnT), Hist.to_hist()
/ to_numpy(). What akstream writes reads back identically; what ROOT writes reads as ROOT (its own bin contents and
errors) and as uproot (values, variances, edges of to_hist()); profiles and THnSparse are refused."""
import array

import numpy as np
import pytest

from akstream import root

hist = pytest.importorskip("hist")


def _hist_objects():
    rng = np.random.default_rng(7)
    h1 = hist.Hist(hist.axis.Regular(20, 0, 10, name="x", label="m_{ll} [GeV]"), storage=hist.storage.Weight())
    h1.fill(rng.normal(5, 3, 2000), weight=rng.normal(1, 0.3, 2000))
    h2 = hist.Hist(hist.axis.Variable([0, 1, 3, 7], name="a"), hist.axis.Integer(-2, 3, name="b"))
    h2.fill(rng.uniform(-1, 8, 500), rng.integers(-3, 5, 500))
    h3 = hist.Hist(hist.axis.StrCategory(["DY", "VBF", "ggH"], name="s"), hist.axis.Regular(3, 0, 3, name="y"),
                   hist.axis.Variable([-1, 0, 0.5, 1], name="z"), storage=hist.storage.Weight())
    h3.fill(rng.choice(["DY", "VBF", "ggH", "tt"], 300), rng.uniform(-1, 4, 300), rng.uniform(-1.2, 1.2, 300),
            weight=rng.uniform(0, 2, 300))
    h4 = hist.Hist(*[hist.axis.Regular(3, 0, 1, name=f"v{i}") for i in range(4)], storage=hist.storage.Weight())
    h4.fill(*rng.uniform(-0.1, 1.1, (4, 400)), weight=rng.uniform(0.5, 1.5, 400))
    return {"h1": h1, "a/h2": h2, "a/b/h3": h3, "a/b/h4": h4}


def test_round_trip_of_what_akstream_writes(tmp_path):
    path = str(tmp_path / "w.root")
    objs = _hist_objects()
    written = {}
    with root.recreate(path) as w:
        for k, h in objs.items():
            w[k] = h
            written[k] = root.as_hist(h)
        w.put("np", np.histogram(np.arange(10.0), bins=[0, 2, 5, 10]), entries=10)
    f = root.open(path)
    assert set(f.keys()) >= {"h1;1", "a;1", "a/h2;1", "a/b;1", "a/b/h3;1", "a/b/h4;1", "np;1"}
    assert f.classnames()["a/b/h4;1"] == "THnT<double>" and isinstance(f["a"], root.Directory)
    assert f["a"].keys() == ["h2;1", "b;1", "b/h3;1", "b/h4;1"]
    for k, want in written.items():
        got = f[k]
        assert isinstance(got, root.Hist) and got.name == k.split("/")[-1]
        np.testing.assert_array_equal(got.values, want.values)
        if want.variances is None:
            assert got.variances is None
        else:
            np.testing.assert_array_equal(got.variances, want.variances)
        for ga, wa in zip(got.axes, want.axes):
            assert (ga.nbins, ga.labels, ga.title) == (wa.nbins, wa.labels, wa.title)
            np.testing.assert_array_equal(ga.bin_edges(), wa.bin_edges())
        back = got.to_hist()  # the same hist as the one written (flow bins included)
        orig = objs[k]
        np.testing.assert_array_equal(back.values(), orig.values())
        if orig.storage_type is hist.storage.Weight:
            np.testing.assert_array_equal(back.variances(), orig.variances())
    assert f["np"].entries == 10 and f["np"].to_numpy()[0].tolist() == [2, 3, 5]
    np.testing.assert_array_equal(f["np"].to_numpy()[1], [0, 2, 5, 10])
    # a read histogram is written back as it is
    with root.recreate(str(tmp_path / "again.root")) as w:
        w["h"] = f["a/b/h3"]
    again = root.open(str(tmp_path / "again.root"))["h"]
    np.testing.assert_array_equal(again.values, f["a/b/h3"].values)
    assert again.entries == f["a/b/h3"].entries and again.axes[0].labels == ["DY", "VBF", "ggH"]


TYPES = ["D", "F", "I", "S", "C", "L"]


@pytest.fixture(scope="module")
def root_file(tmp_path_factory):
    """histograms written by ROOT: every TH content type in 1, 2 and 3 dimensions, labels, THnT."""
    ROOT = pytest.importorskip("ROOT")
    path = str(tmp_path_factory.mktemp("rootw") / "h.root")
    rng = np.random.default_rng(11)
    f = ROOT.TFile(path, "RECREATE")
    keep = []
    for t in TYPES:
        h1 = getattr(ROOT, f"TH1{t}")(f"h1{t}", f"one {t}", 6, -1.5, 4.5)
        h2 = getattr(ROOT, f"TH2{t}")(f"h2{t}", "", 3, array.array("d", [0, 1, 4, 9]), 2, array.array("d", [-1, 0, 1]))
        h3 = getattr(ROOT, f"TH3{t}")(f"h3{t}", "", 2, 0, 1, 3, 0, 3, 2, -5, 5)
        for h, nd in ((h1, 1), (h2, 2), (h3, 3)):
            if t in ("D", "F"):
                h.Sumw2()
            for _ in range(200):
                x = rng.uniform(-3, 10, nd)
                h.Fill(*x, *([float(rng.uniform(0.5, 2))] if t in ("D", "F") else []))
    lab = ROOT.TH1D("lab", "", 3, 0, 3)
    lab.Sumw2()
    for k, s in enumerate(["DY", "VBF", "ggH"]):
        lab.Fill(s, k + 1.5)
    part = ROOT.TH1D("part", "", 4, 0, 4)
    part.GetXaxis().SetBinLabel(2, "two")
    part.Fill(1.5, 3)
    for t, name in (("D", "THnD"), ("F", "THnF"), ("I", "THnI")):
        hn = getattr(ROOT, name)(f"hn{t}", "", 3, array.array("i", [2, 3, 2]), array.array("d", [0, 0, -1]),
                                 array.array("d", [1, 3, 1]))
        if t == "D":
            hn.Sumw2()
        for _ in range(100):
            hn.Fill(array.array("d", rng.uniform(-0.2, 3.2, 3)), 1.0 if t != "D" else float(rng.uniform(0.5, 2)))
        keep.append(hn)
    prof = ROOT.TProfile("prof", "", 3, 0, 1)
    prof.Fill(0.5, 2.0)
    sparse = ROOT.THnSparseD("sparse", "", 2, array.array("i", [3, 3]), array.array("d", [0, 0]), array.array("d", [1, 1]))
    keep += [prof, sparse]
    f.Write()
    for h in keep:
        h.Write()
    f.Close()
    return path


def _root_bins(path, name):
    """ROOT's own (contents, errors) of every cell, in the global (TH) / linear (THn) bin order."""
    ROOT = pytest.importorskip("ROOT")
    ROOT.gInterpreter.Declare("double aks_r_c(THnBase *h, Long64_t b) { return h->GetBinContent(b); }\n"
                              "double aks_r_e(THnBase *h, Long64_t b) { return h->GetBinError2(b); }")
    f = ROOT.TFile.Open(path)
    h = f.Get(name)
    if h.InheritsFrom("THnBase"):
        n = h.GetNbins()
        return np.array([ROOT.aks_r_c(h, b) for b in range(n)]), np.array([ROOT.aks_r_e(h, b) for b in range(n)])
    n = h.GetNcells()
    return np.array([h.GetBinContent(b) for b in range(n)]), np.array([h.GetBinError(b) ** 2 for b in range(n)])


@pytest.mark.parametrize("name", [f"h{d}{t}" for d in (1, 2, 3) for t in TYPES] + ["lab", "part", "hnD", "hnF", "hnI"])
def test_root_written_as_root_reads_them(root_file, name):
    h = root.open(root_file)[name]
    thn = name.startswith("hn")
    order = "C" if thn else "F"
    contents, err2 = _root_bins(root_file, name)
    np.testing.assert_array_equal(h.values.ravel(order=order), contents)
    if h.variances is not None:
        np.testing.assert_allclose(h.variances.ravel(order=order), err2, rtol=1e-15)
    elif not thn:
        np.testing.assert_allclose(np.abs(h.values.ravel(order=order)), err2, rtol=1e-15)  # sqrt(|w|) errors
    if name[:2] in ("h1", "h2", "h3") and not thn:
        t = name[2]
        assert h.cls == f"TH{name[1]}{t}" and (h.variances is not None) == (t in ("D", "F"))


@pytest.mark.parametrize("name", [f"h{d}{t}" for d in (1, 2, 3) for t in TYPES] + ["lab"])
def test_to_hist_as_uproot(root_file, name):
    uproot = pytest.importorskip("uproot")
    ours = root.open(root_file)[name].to_hist()
    theirs = uproot.open(root_file)[name].to_hist()
    np.testing.assert_array_equal(ours.values(flow=True), theirs.values(flow=True))
    if theirs.storage_type is hist.storage.Weight:
        np.testing.assert_allclose(ours.variances(flow=True), theirs.variances(flow=True), rtol=1e-15)
    for a, b in zip(ours.axes, theirs.axes):
        assert type(a) is type(b)
        if hasattr(b, "edges") and not isinstance(b, hist.axis.StrCategory):
            np.testing.assert_allclose(a.edges, b.edges, rtol=1e-15)
        else:
            assert list(a) == list(b)


def test_labels_stats_and_refusals(root_file):
    f = root.open(root_file)
    lab = f["lab"]
    assert lab.axes[0].labels == ["DY", "VBF", "ggH"] and lab.to_hist().axes[0].value(1) == "VBF"
    part = f["part"]  # one label only: a numeric axis, the label kept on the side
    assert part.axes[0].labels is None and part.axes[0].bin_labels == ["", "two", "", ""]
    h1 = f["h1D"]
    assert h1.title == "one D" and h1.stats["tsumw"] > 0 and len(h1.stats["tsumwx"]) == 1
    assert len(f["h3F"].stats["tsumwx"]) == 3 and len(f["hnD"].stats["tsumwx2"]) == 3
    with pytest.raises(TypeError, match="TProfile"):
        f["prof"]
    with pytest.raises(TypeError, match="THnSparse"):
        f["sparse"]
    with pytest.raises(KeyError):
        f["nope"]
    v, e = f["h2D"].to_numpy()[0], f["h2D"].to_numpy()[1:]
    assert v.shape == (3, 2) and e[0].tolist() == [0, 1, 4, 9] and e[1].tolist() == [-1, 0, 1]
    assert np.isinf(f["h1D"].to_numpy(flow=True)[1][0])
