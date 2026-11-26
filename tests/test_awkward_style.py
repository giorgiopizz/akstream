"""awkward-style code on lazy columns: x[mask] with one boolean per row selects rows (as in awkward, the same rows as
df[mask]); ak.flatten intermediates that come back to rows (ak.unflatten(..., counts)); tuple-returning functions.
Checked against the same code on the arrays, under sparse and dense variations, with workers, and written to one file."""
import awkward as ak
import numpy as np
import pytest
import uproot

import akstream as aks

vector = pytest.importorskip("vector")
vector.register_awkward()

VARIATIONS = (("nominal", "pt"), ("jes:up", "pt_jes_up"), ("jes:down", "pt_jes_down"), ("jer4:up", "pt_jer4_up"),
              ("jer4:down", "pt_jer4_down"))


def vary(df):
    df.vary("Jet_pt", up="Jet_pt_jes_up", down="Jet_pt_jes_down", name="jes")
    df.vary("Jet_pt", up="Jet_pt_jer4_up", down="Jet_pt_jer4_down", name="jer4")


def jets_of(J, pt):
    return ak.zip({"pt": J[pt], "eta": J.eta, "phi": J.phi, "mass": J.mass}, with_name="Momentum4D")


def leading_pair(E, J):
    """events with two jets above 30 GeV (a row mask inside the expression), their mass; per-event weight taken along."""
    v = J[J.pt > 30]
    two = ak.num(v, axis=1) >= 2
    v2 = v[two]
    return (v2[:, 0] + v2[:, 1]).mass, E.genWeight[two], E.mll[two]


def object_level(J):
    """ak.flatten -> object-level maths -> ak.unflatten back to rows."""
    flat = ak.flatten(J.pt)
    scaled = ak.unflatten(np.sqrt(flat) * 2 + ak.flatten(J.eta), ak.num(J.pt, axis=1))
    return ak.sum(scaled[scaled > 9], axis=1)


def eager(raw, pt):
    J = jets_of(raw.Jet, pt)
    m, w, mll = leading_pair(raw, J)
    return np.asarray(m), np.asarray(w), np.asarray(mll), np.asarray(object_level(J))


def booked(df):
    J = jets_of(df.Jet, "pt")
    m, w, mll = leading_pair(df, J)
    return [df.hist(m, bins=40, range=(0, 1500), weight=w), df.hist(mll, bins=20, range=(70, 150)),
            df.hist(object_level(J), bins=30, range=(0, 300)), df.sum(m, weight=w)]


def check(got, ref):
    m, w, mll, obj = ref
    np.testing.assert_allclose(got[0].values(), np.histogram(m, 40, (0, 1500), weights=w)[0], rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(got[1].values(), np.histogram(mll, 20, (70, 150))[0])
    np.testing.assert_array_equal(got[2].values(), np.histogram(obj, 30, (0, 300))[0])
    assert got[3] == pytest.approx(float(np.sum(m * w)), rel=1e-10)


def test_row_masks_and_flatten_nominal(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    check(aks.compute(*booked(df)), eager(raw, "pt"))


@pytest.mark.parametrize("workers", [1, 2])
def test_under_variations(events_file, raw, workers):
    """jes moves every jet (dense), jer4 a few (sparse): the selection inside the expression and the flatten
    intermediates change on some rows only."""
    df = aks.read_root(events_file, step=2500)
    vary(df)
    got = aks.compute(*(aks.varied(r) for r in booked(df)), workers=workers)
    for v, pt in VARIATIONS:
        check([g[v] for g in got], eager(raw, pt))


def test_validate_against_brute_force(events_file):
    df = aks.read_root(events_file, step=4000)
    vary(df)
    aks.compute(*(aks.varied(r) for r in booked(df)), validate=True)  # every variation vs a full recomputation


def test_the_same_rows_as_a_frame_selection(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    m = df.mll > 100
    sel = df[m]
    combined = sel.mu1_pt * df.mu2_pt[m]  # a df[m] column with an x[m] one: one selection
    h = sel.hist(combined, bins=30, range=(0, 30000))
    keep = np.asarray(raw.mll > 100)
    ref = np.asarray(raw.mu1_pt)[keep] * np.asarray(raw.mu2_pt)[keep]
    np.testing.assert_array_equal(h.value.values(), np.histogram(ref, 30, (0, 30000))[0])
    # booked on the frame, with a column of a selection below it: the result is on the selection's rows
    h2 = df.hist(df.mll[m], bins=20, range=(70, 150), weight=df.genWeight)
    np.testing.assert_allclose(h2.value.values(), np.histogram(np.asarray(raw.mll)[keep], 20, (70, 150),
                                                               weights=np.asarray(raw.genWeight)[keep])[0], rtol=1e-12)


def test_varied_one_file_with_flatten_intermediates(events_file, raw, tmp_path):
    """to_root of every variation in one file: the nominal columns on rows only a variation selects are computed
    there (the flatten intermediate recomputed on those rows)."""
    df = aks.read_root(events_file, step=3000)
    vary(df)
    df["obj"] = object_level(jets_of(df.Jet, "pt"))
    sel = df[df.obj > 150]
    info = aks.varied(sel.to_root(tmp_path / "all.root", ["obj", "event"])).value
    t = uproot.open(info["files"][0] if isinstance(info, dict) and "files" in info else
                    next(iter(info.values()))["files"][0])["Events"].arrays(library="np")
    for v, pt in VARIATIONS:
        obj = np.asarray(object_level(jets_of(raw.Jet, pt)))
        ev = np.asarray(raw.event)
        if v == "nominal":
            rows = t["event"]  # every written row: the nominal value, even where only a variation selects it
            np.testing.assert_allclose(t["obj"], obj[rows], rtol=1e-12)
            np.testing.assert_array_equal(t["event"][t["passed"]], ev[obj > 150])
        else:
            name = v.replace(":", "_")
            if f"obj__{name}" in t:
                ok = t[f"passed__{name}"]
                np.testing.assert_allclose(t[f"obj__{name}"][ok], obj[t["event"][ok]], rtol=1e-12)
                np.testing.assert_array_equal(t["event"][ok], ev[obj > 150])


def test_tuple_functions_and_one_per_row_flatten(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    mll_per_jet, pt = ak.broadcast_arrays(df.mll, df.Jet.pt)
    eta, phi = ak.unzip(df.Jet[["eta", "phi"]])
    lead_eta = ak.flatten(df.Jet.eta[ak.argmax(df.Jet.pt, axis=1, keepdims=True)])  # one value per row (None: no jet)
    got = df.peek(ak.sum(mll_per_jet * pt, axis=1), n=20_000)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ak.sum(raw.mll * raw.Jet.pt, axis=1)), rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(ak.flatten(df.peek(eta - phi, n=20_000))),
                                  np.asarray(ak.flatten(raw.Jet.eta - raw.Jet.phi)))
    ref = ak.flatten(raw.Jet.eta[ak.argmax(raw.Jet.pt, axis=1, keepdims=True)])
    assert ak.to_list(df.peek(lead_eta, n=20_000)) == ak.to_list(ref)


def test_refusals(events_file):
    df = aks.read_root(events_file)
    flat = ak.flatten(df.Jet.pt)
    with pytest.raises(ValueError, match="not one value per row"):
        df.hist(flat, bins=10, range=(0, 100))
    with pytest.raises(ValueError, match="not one value per row"):
        df[df.mll > 100].hist(flat * 1, bins=10, range=(0, 100))
    with pytest.raises(ValueError, match="one boolean per row"):
        df[flat > 30]
    with pytest.raises(ValueError, match="two different selections"):
        df.hist(df.mll[df.mll > 100] , weight=df.genWeight[df.mll < 90], bins=10, range=(0, 200))
