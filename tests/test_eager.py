"""Eager mode (aks.eager, aks.value): columns computed when they are defined, on the first chunk of the input; the
graph and the results are those of lazy mode."""
import sys

import awkward as ak
import numpy as np
import pytest

import akstream as aks
import akstream.eager_mode as em


@pytest.fixture
def eager():
    with aks.eager():
        yield
    assert not em.ON


def first(raw, field, n=3000):
    return np.asarray(raw[field])[:n]


def test_value_without_eager_mode(events_file, raw):
    df = aks.read_root(events_file, step=3000)
    np.testing.assert_array_equal(aks.value(df.mll), first(raw, "mll"))
    ht = aks.sum(df.Jet.pt[df.Jet.pt > 30], axis=1)
    np.testing.assert_allclose(aks.value(ht), ak.to_numpy(ak.sum(raw.Jet.pt[raw.Jet.pt > 30], axis=1))[:3000])
    assert repr(df.mll).startswith("Expr(<source")  # lazy repr: nothing computed


def test_error_on_the_defining_line(events_file):
    df = aks.read_root(events_file, step=3000)
    bad = df.Jet.pt + df.Jet.pt[df.Jet.pt > 30]  # lazy: nothing computed, no error yet
    with pytest.raises(Exception):
        aks.value(bad)
    with aks.eager():
        df = aks.read_root(events_file, step=3000)
        df["x"] = df.mll * 2
        with pytest.raises(Exception) as err:
            df["bad"] = df.Jet.pt + df.Jet.pt[df.Jet.pt > 30]  # jagged lengths differ: raised here, eagerly
    if sys.version_info >= (3, 11):
        assert any("akstream eager mode" in note and "entries [0, 3000)" in note for note in err.value.__notes__)


def test_selection_rows_and_repr(events_file, raw, eager):
    df = aks.read_root(events_file, step=3000)
    sel = df.filter(df.mll > 120)
    keep = first(raw, "mll") > 120
    assert f"{keep.sum()} of 3000 rows" in repr(sel)
    np.testing.assert_array_equal(aks.value(sel.mu1_pt), first(raw, "mu1_pt")[keep])
    text = repr(sel.mll)
    assert "entries [0, 3000)" in text and f"{keep.sum()} rows" in text
    assert "pt" in repr(df.Jet)
    with pytest.raises(TypeError, match="no truth value"):  # the same rules as lazy mode
        bool(df.mll > 100)
    with pytest.raises(TypeError, match="no length"):
        len(df.mll)


def test_whole_first_chunk_by_default_and_entries(events_file, raw):
    with aks.eager():
        df = aks.read_root(events_file, step=7000)
        assert len(aks.value(df.mll)) == 7000  # every entry of the first chunk
    with aks.eager(entries=100):
        df = aks.read_root(events_file, step=7000)
        np.testing.assert_array_equal(aks.value(df.mll), first(raw, "mll", 100))
    assert not em.ON and em.ENTRIES is None


def test_variation(events_file, raw, eager):
    df = aks.read_root(events_file, step=3000)
    df.vary("Jet_pt", up="Jet_pt_jer4_up", down="Jet_pt_jer4_down", name="jer4")
    ht = aks.sum(df.Jet.pt, axis=1)
    np.testing.assert_allclose(aks.value(ht, variation="jer4:up"),
                               ak.to_numpy(ak.sum(raw.Jet.pt_jer4_up, axis=1))[:3000])
    np.testing.assert_allclose(aks.value(ht), ak.to_numpy(ak.sum(raw.Jet.pt, axis=1))[:3000])
    with pytest.raises(KeyError, match="does not change"):
        aks.value(df.mll, variation="jer4:up")


def _book(df):
    df.vary("Jet_pt", up="Jet_pt_jer4_up", down="Jet_pt_jer4_down", name="jer4")
    df["ht"] = aks.sum(df.Jet.pt[df.Jet.pt > 30], axis=1)
    df["s"] = aks.apply(lambda ht, m: np.tanh(ht / 300.0) * m, df.ht, df.mll)  # traced
    sel = df.filter(df.mll > 100)
    return df, aks.varied(sel.hist("s", bins=20, range=(0, 150), weight="genWeight"))


def test_same_graph_and_results(events_file):
    _, h = _book(aks.read_root(events_file, step=3000))
    lazy = aks.compute(h)[0]
    with aks.eager():
        df, h = _book(aks.read_root(events_file, step=3000))
        assert df.s.node.opaque is None  # traced as in lazy mode
    got = aks.compute(h)[0]
    assert set(got) == set(lazy) == {"nominal", "jer4:up", "jer4:down"}
    for k in lazy:
        np.testing.assert_array_equal(got[k].values(), lazy[k].values())


def test_untraceable_apply_is_computed(events_file, raw, eager):
    def twice(m):
        return m * (2.0 if len(m) else 1.0)  # len: not traceable, the opaque call on the arrays
    df = aks.read_root(events_file, step=3000)
    out = aks.apply(twice, df.mll)
    assert out.node.opaque == "apply"
    np.testing.assert_array_equal(aks.value(out), 2.0 * first(raw, "mll"))


def test_sum_in_expression(events_file, raw, eager):
    df = aks.read_root(events_file, step=3000)
    with pytest.warns(RuntimeWarning, match="eager chunk"):
        w = df.genWeight / df.sum("genWeight")
    g = first(raw, "genWeight")
    np.testing.assert_allclose(aks.value(w), g / g.sum())


def test_sample(two_files, eager):
    samples = {"a": {"files": two_files[0]}, "b": {"files": two_files[1]}}
    assert "(sample a)" in repr(aks.read_samples(samples, step=1000).mll)
    with aks.eager(sample="b"):
        assert "(sample b)" in repr(aks.read_samples(samples, step=1000).mll)
    with pytest.raises(ValueError, match="no such sample"):
        with aks.eager(sample="c"):
            aks.read_samples(samples, step=1000).mll
