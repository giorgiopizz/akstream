"""Plain awkward and scikit-hep vector code on lazy columns: ak.<function>(...) dispatches to the lazy version,
ak.zip(..., with_name="Momentum4D") and vector.zip give vector records, their properties and methods are lazy; checked
against the same code on the arrays (selections, workers, variations)."""
import awkward as ak
import numpy as np
import pytest

import akstream as aks

vector = pytest.importorskip("vector")
vector.register_awkward()

AXES = dict(bins=40, range=(0, 2000))


def dijet(jets):
    """the same code for arrays and lazy columns: leading-pt jets above 30 GeV, the largest pair mass, the smallest
    pair dR, the scalar pt sum."""
    j = ak.zip({"pt": jets.pt, "eta": jets.eta, "phi": jets.phi, "mass": jets.mass}, with_name="Momentum4D")
    j = j[j.pt > 30]
    pairs = ak.combinations(j, 2, fields=["a", "b"])
    mjj = ak.fill_none(ak.max((pairs.a + pairs.b).mass, axis=1), -1.0)
    drmin = ak.fill_none(ak.min(pairs.a.deltaR(pairs.b), axis=1), -1.0)
    return mjj, drmin, ak.sum(j.pt, axis=1)


def reference(raw, pt="pt", keep=None):
    jets = ak.zip({"pt": raw.Jet[pt], "eta": raw.Jet.eta, "phi": raw.Jet.phi, "mass": raw.Jet.mass})
    out = [np.asarray(x) for x in dijet(jets)]
    return out if keep is None else [x[keep] for x in out]


def hists(df, cols):
    mjj, drmin, ht = cols
    return [df.hist(mjj, **AXES), df.hist(drmin, bins=30, range=(-1, 6)), df.hist(ht, bins=40, range=(0, 1000))]


def check(got, ref):
    for h, (x, axes) in zip(got, zip(ref, (AXES, dict(bins=30, range=(-1, 6)), dict(bins=40, range=(0, 1000))))):
        values = h.values() if hasattr(h, "values") else h
        np.testing.assert_array_equal(values, np.histogram(x, axes["bins"], axes["range"])[0])


def test_ak_zip_with_name_on_lazy_columns(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    j = ak.zip({"pt": df.Jet.pt, "eta": df.Jet.eta, "phi": df.Jet.phi, "mass": df.Jet.mass}, with_name="Momentum4D")
    assert isinstance(j, aks.Expr) and isinstance(j.px, aks.Expr) and isinstance(j.deltaR(j), aks.Expr)
    check(aks.compute(*hists(df, dijet(df.Jet))), reference(raw))
    np.testing.assert_allclose(np.asarray(ak.flatten(df.peek(j.px, n=50))), np.asarray(ak.flatten(
        vector.zip({"pt": raw.Jet.pt[:50], "eta": raw.Jet.eta[:50], "phi": raw.Jet.phi[:50],
                    "mass": raw.Jet.mass[:50]}).px)), rtol=0, atol=0)


def test_vector_zip_and_aks_zip(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    a = vector.zip({"pt": df.Jet.pt, "eta": df.Jet.eta, "phi": df.Jet.phi, "mass": df.Jet.mass})
    b = aks.zip({"pt": df.Jet.pt, "eta": df.Jet.eta, "phi": df.Jet.phi, "mass": df.Jet.mass}, with_name="Momentum4D")
    ra = vector.zip({"pt": raw.Jet.pt, "eta": raw.Jet.eta, "phi": raw.Jet.phi, "mass": raw.Jet.mass})
    for v in (a, b):
        m = df.peek(ak.sum(v.rapidity, axis=1), n=20_000)
        np.testing.assert_array_equal(np.asarray(m), np.asarray(ak.sum(ra.rapidity, axis=1)))


def test_after_a_selection_with_workers(events_file, raw):
    df = aks.read_root(events_file, step=2000)
    sel = df[df.mll > 100]
    got = aks.compute(*hists(sel, dijet(sel.Jet)), workers=2)  # vector registered in the worker processes
    check(got, reference(raw, keep=np.asarray(raw.mll > 100)))


def test_under_variations(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    df.vary("Jet_pt", up="Jet_pt_jes_up", down="Jet_pt_jes_down", name="jes")
    sel = df[df.mll > 90]
    got = aks.compute(*(aks.varied(h) for h in hists(sel, dijet(sel.Jet))))
    keep = np.asarray(raw.mll > 90)
    for v, pt in (("nominal", "pt"), ("jes:up", "pt_jes_up"), ("jes:down", "pt_jes_down")):
        check([g[v] for g in got], reference(raw, pt, keep))


def test_plain_awkward_functions_on_lazy_columns(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    n, s = ak.num(df.Jet.pt, axis=1), ak.sum(df.Jet.pt[df.Jet.pt > 30], axis=1)
    assert isinstance(n, aks.Expr) and isinstance(s, aks.Expr)
    np.testing.assert_array_equal(np.asarray(df.peek(n, n=20_000)), np.asarray(ak.num(raw.Jet.pt, axis=1)))
    np.testing.assert_array_equal(np.asarray(df.peek(s, n=20_000)),
                                  np.asarray(ak.sum(raw.Jet.pt[raw.Jet.pt > 30], axis=1)))
    assert set(ak.fields(df.Jet)) >= {"pt", "eta", "phi", "mass"}
    assert isinstance(ak.zip({"pt": df.Jet.pt, "eta": df.Jet.eta}), aks.Collection)  # plain zip: as aks.zip
    with pytest.raises(Exception, match="across rows"):
        df.peek(ak.sum(df.mll, axis=0), n=10)


def test_user_function_records_in_workers(events_file, raw):
    """records built by a user function carry the vector behavior in worker processes too."""
    def build(pt, eta, phi, mass):
        return ak.zip({"pt": pt, "eta": eta, "phi": phi, "mass": mass}, with_name="Momentum4D")
    df = aks.read_root(events_file, step=2000)
    v = aks.apply(build, df.Jet.pt, df.Jet.eta, df.Jet.phi, df.Jet.mass)
    h = df.hist(ak.sum(v.px, axis=1), bins=50, range=(-500, 500))
    aks.compute(h, workers=2)
    ra = vector.zip({"pt": raw.Jet.pt, "eta": raw.Jet.eta, "phi": raw.Jet.phi, "mass": raw.Jet.mass})
    np.testing.assert_array_equal(h.value.values(), np.histogram(np.asarray(ak.sum(ra.px, axis=1)), 50, (-500, 500))[0])


def test_calls_that_are_not_methods(events_file):
    df = aks.read_root(events_file)
    with pytest.raises(TypeError, match="not callable"):
        df.mll(3)
    with pytest.raises(TypeError, match="counts"):
        aks.zip({"pt": df.Jet.pt}, counts=df.event, with_name="Momentum2D")
