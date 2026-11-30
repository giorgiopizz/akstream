"""aks.explain (the plan as text, analyze=True with the opaque calls' rows) and the ApplyWarning of a needless apply."""
import warnings

import numpy as np
import pytest

import akstream as aks


def _ht_loop(pt):  # a Python loop over values: does not trace
    return np.array([sum(x for x in row if x > 30) for row in pt.tolist()], np.float64)


def _ht_lazy(pt):
    return aks.sum(pt[pt > 30], axis=1)


def _frame(events_file):
    df = aks.read_root(events_file, step=5_000)
    df.vary("Jet_pt", up="Jet_pt_jes_up", down="Jet_pt_jes_down", name="jes")
    return df


def test_explain_lists_reads_results_variations_and_opaque_calls(events_file):
    df = _frame(events_file)
    df["ht"] = aks.apply(_ht_loop, df.Jet.pt)
    sel = df[df.mll > 100]
    h = aks.varied(sel.hist("ht", bins=10, range=(0, 500), weight="genWeight"))
    text = aks.explain(h)
    assert "read in bulk: 5 branches: Jet_pt, Jet_pt_jes_down, Jet_pt_jes_up, genWeight, mll" in text
    assert "S1 = S0[" in text and "on S1, 2 variations" in text
    assert "jes:up, jes:down: replace Jet_pt" in text and "reaches _ht_loop" in text
    assert "_ht_loop n" in text and "(user function): 1 inputs" in text
    assert "did not trace (TypeError: a lazy column cannot be iterated)" in text
    assert not h._done  # explain does not compute
    verbose = h.explain(verbose=True)
    assert "nodes (evaluation order):" in verbose and "[opaque; expensive]" in verbose


def test_explain_analyze_counts_the_opaque_rows(events_file, raw):
    df = _frame(events_file)
    df["ht"] = aks.apply(_ht_loop, df.Jet.pt)
    h = aks.varied(df.hist("ht", bins=10, range=(0, 500)))
    text = aks.explain(h, analyze=True)
    assert h._done
    (o,) = aks.last_stats["opaque"].values()
    assert o["name"] == "_ht_loop" and o["kind"] == "apply"
    assert o["nominal_rows"] == len(raw)
    assert 0 < o["variation_rows"] <= 2 * len(raw)
    assert f"nominal {len(raw):,} rows" in text


def test_no_opaque_calls_when_everything_traces(events_file):
    df = _frame(events_file)
    df["ht"] = _ht_lazy(df.Jet.pt)
    text = aks.explain(aks.varied(df.hist("ht", bins=10, range=(0, 500))))
    assert "opaque calls: none" in text


def test_needless_apply_warns(events_file, raw):
    df = _frame(events_file)
    with pytest.warns(aks.ApplyWarning, match=r"aks.apply\(_ht_lazy\): it traced"):
        df["ht"] = aks.apply(_ht_lazy, df.Jet.pt)
    with warnings.catch_warnings():
        warnings.simplefilter("error", aks.ApplyWarning)
        df["ht2"] = aks.apply(_ht_loop, df.Jet.pt)  # opaque: no warning
        df["ht3"] = aks.apply(_ht_lazy, df.Jet.pt, trace=False)
    got = aks.compute(df.hist("ht", bins=10, range=(0, 500)), df.hist("ht2", bins=10, range=(0, 500)))
    np.testing.assert_array_equal(got[0].values(), got[1].values())


def test_cutflow_in_compute_and_explain(events_file):
    """a cutflow given to compute() is filled in the same pass as the other results (and explained with them)."""
    df = aks.read_root(events_file, step=3000)
    sel = df.filter(df.mll > 90, name="mll").filter("mu1_pt > 30", name="pt")
    h = sel.hist("mll", bins=10, range=(70, 150))
    rep = sel.report()
    out = aks.compute(h, rep)
    assert [row[:2] for row in out[1]] == [row[:2] for row in rep.value]  # (efficiency of the first row: nan)
    assert [row[0] for row in out[1]] == ["all entries", "mll", "pt"]
    assert out[1][0][1] == 20_000 and out[1][-1][1] == h.value.sum().value
    assert "mll" in aks.explain(h, sel.report())
