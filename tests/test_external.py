"""aks.elementwise and aks.correction: correctionlib against correctionlib's own evaluate on the same arrays: per-event and per-jet inputs, a string
input, a varied input (validated by brute force), workers, one node per correction."""
import gzip
import json

import awkward as ak
import numpy as np
import pytest

import akstream as aks

correctionlib = pytest.importorskip("correctionlib")
schema = pytest.importorskip("correctionlib.schemav2")


@pytest.fixture(scope="module")
def cset_path(tmp_path_factory):
    """a jet-like scale factor sf(eta, pt, syst) binned in |eta| with a formula in pt, and an event weight w(mll)."""
    def formula(expr):
        return schema.Formula(nodetype="formula", expression=expr, parser="TFormula", variables=["pt"])
    jet = schema.Correction(
        name="jet_sf", version=1,
        inputs=[schema.Variable(name="eta", type="real"), schema.Variable(name="pt", type="real"),
                schema.Variable(name="syst", type="string")],
        output=schema.Variable(name="sf", type="real"),
        data=schema.Category(nodetype="category", input="syst", content=[
            schema.CategoryItem(key=k, value=schema.Binning(
                nodetype="binning", input="eta", edges=[-5.0, -2.5, 0.0, 2.5, 5.0], flow="clamp",
                content=[formula(f"{a}+{b}*log(x)") for a, b in ((1.01, 0.001), (0.99, 0.002), (1.0, 0.003),
                                                                  (1.02 + d, 0.0005))]))
            for k, d in (("nom", 0.0), ("up", 0.01))]))
    evt = schema.Correction(
        name="evt_w", version=1,
        inputs=[schema.Variable(name="mll", type="real"), schema.Variable(name="n", type="int")],
        output=schema.Variable(name="w", type="real"),
        data=schema.Binning(nodetype="binning", input="mll", edges=[70.0, 90.0, 110.0, 150.0], flow="clamp",
                            content=[0.9, 1.0, 1.1]))
    path = tmp_path_factory.mktemp("corr") / "sf.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(json.loads(schema.CorrectionSet(schema_version=2, corrections=[jet, evt]).model_dump_json(
            exclude_unset=True)), f)
    return str(path)


def _reference(cset_path, eta, pt, syst):
    c = correctionlib.CorrectionSet.from_file(cset_path)["jet_sf"]
    flat = c.evaluate(np.asarray(ak.flatten(eta), np.float64), np.asarray(ak.flatten(pt), np.float64), syst)
    return ak.unflatten(flat, ak.num(pt))


def test_jagged_and_per_event_inputs(events_file, raw, cset_path):
    df = aks.read_root(events_file, step=3_000)
    sf = aks.correction(cset_path, "jet_sf")
    w = aks.correction(cset_path, "evt_w")
    df["jet_sf"] = sf(df.Jet.eta, df.Jet.pt, "nom")
    df["w"] = w(df.mll, aks.num(df.Jet.pt, axis=1))
    out = df.collect(["jet_sf", "w"]).value
    assert ak.all(out["jet_sf"] == _reference(cset_path, raw.Jet.eta, raw.Jet.pt, "nom"))
    ref_w = correctionlib.CorrectionSet.from_file(cset_path)["evt_w"].evaluate(np.asarray(raw.mll, np.float64),
                                                                               np.asarray(ak.num(raw.Jet.pt)))
    np.testing.assert_array_equal(np.asarray(out["w"]), ref_w)
    assert sf.inputs == [("eta", "real"), ("pt", "real"), ("syst", "string")]


def test_varied_input_validated(events_file, raw, cset_path):
    df = aks.read_root(events_file, step=3_000)
    df.vary("Jet_pt", up="Jet_pt_jer4_up", down="Jet_pt_jer4_down", name="jer4")
    sf = aks.correction(cset_path, "jet_sf")
    df["ht"] = aks.sum(df.Jet.pt * sf(df.Jet.eta, df.Jet.pt, "nom"), axis=1)
    got = aks.compute(aks.varied(df.hist("ht", bins=30, range=(0, 600))), validate=100)[0]
    for v, pt in (("nominal", raw.Jet.pt), ("jer4:up", raw.Jet.pt_jer4_up)):
        ht = ak.to_numpy(ak.sum(pt * _reference(cset_path, raw.Jet.eta, pt, "nom"), axis=1))
        np.testing.assert_array_equal(got[v].values(), np.histogram(ht, bins=30, range=(0, 600))[0])
    o = [x for x in aks.last_stats["opaque"].values() if x["kind"] == "correction"]
    assert len(o) == 1 and o[0]["nominal_rows"] == len(raw) and o[0]["variation_rows"] < len(raw)


def test_workers_and_one_node_per_correction(events_file, raw, cset_path):
    df = aks.read_root(events_file, step=3_000)
    a = aks.correction(cset_path, "jet_sf")(df.Jet.eta, df.Jet.pt, "up")
    b = aks.correction(cset_path, "jet_sf")(df.Jet.eta, df.Jet.pt, "up")  # another object, the same correction
    assert a.node is b.node
    df["ht"] = aks.sum(a, axis=1)
    got = aks.compute(df.hist("ht", bins=30, range=(0, 600)), workers=2)[0]
    ht = ak.to_numpy(ak.sum(_reference(cset_path, raw.Jet.eta, raw.Jet.pt, "up"), axis=1))
    np.testing.assert_array_equal(got.values(), np.histogram(ht, bins=30, range=(0, 600))[0])


def test_errors(events_file, cset_path):
    df = aks.read_root(events_file, step=3_000)
    sf = aks.correction(cset_path, "jet_sf")
    with pytest.raises(TypeError, match="2 inputs given, the correction takes 3"):
        sf(df.Jet.eta, df.Jet.pt)
    assert "(correctionlib): 2 inputs" in aks.explain(df.hist(aks.sum(sf(df.Jet.eta, df.Jet.pt, "nom"),
                                                                                axis=1), bins=5, range=(0, 10)))


def _smear(pt, eta, k):  # a flat kernel (as a C++ extension would be): one output per element
    return {"pt": pt * (1.0 + k * np.tanh(eta)), "big": pt > 40}


def test_elementwise_kernel(events_file, raw):
    df = aks.read_root(events_file, step=3_000)
    df.vary("Jet_pt", up="Jet_pt_jer4_up", down="Jet_pt_jer4_down", name="jer4")
    smear = aks.elementwise(_smear)
    s = smear(df.Jet.pt, df.Jet.eta, df.mll / 1000.0)  # per-jet and per-event inputs
    df["ht"] = aks.sum(s["pt"][s["big"]], axis=1)
    got = aks.compute(aks.varied(df.hist("ht", bins=30, range=(0, 600))), validate=100)[0]
    for v, pt in (("nominal", raw.Jet.pt), ("jer4:down", raw.Jet.pt_jer4_down)):
        k = ak.broadcast_arrays(np.asarray(raw.mll) / 1000.0, pt)[0]
        sp = pt * (1.0 + k * np.tanh(raw.Jet.eta))
        ht = ak.to_numpy(ak.sum(sp[pt > 40], axis=1))
        np.testing.assert_array_equal(got[v].values(), np.histogram(ht, bins=30, range=(0, 600))[0])
    assert "_smear n" in aks.explain(df.hist("ht", bins=5, range=(0, 10)))
    assert [o["kind"] for o in aks.last_stats["opaque"].values()] == ["kernel"]


def test_onnx_outputs_and_empty_batches(tmp_path, events_file, raw):
    """aks.onnx with several outputs (a dict column), a fixed batch dimension made free, and passes with no row."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 1])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 1])
    w = helper.make_tensor("w", TensorProto.FLOAT, [2, 1], [0.5, -1.0])
    v = helper.make_tensor("v", TensorProto.FLOAT, [2, 1], [1.0, 2.0])
    graph = helper.make_graph([helper.make_node("MatMul", ["input", "w"], ["a"]),
                               helper.make_node("MatMul", ["input", "v"], ["b"])], "g", [x], [a, b], [w, v])
    path = str(tmp_path / "m.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)
    df = aks.read_root(events_file, step=3_000)
    df.vary("mll", up="mll * 1.01", name="s")
    sel = df[df.mll > 149.9]  # few rows: some chunks pass none under the variation
    out = aks.onnx(path, [sel.mll, sel.genWeight], output=["a", "b"], free_batch=True)
    sel["a"], sel["b"] = out["a"], out["b"]
    got = aks.compute(aks.varied(sel.sum("a")), sel.sum("b"))
    m = np.asarray(raw.mll)[np.asarray(raw.mll) > 149.9].astype(np.float32)
    g = np.asarray(raw.genWeight)[np.asarray(raw.mll) > 149.9].astype(np.float32)
    assert got[0]["nominal"] == pytest.approx(float(np.sum(0.5 * m - g)), rel=1e-5)
    assert got[1] == pytest.approx(float(np.sum(m + 2 * g)), rel=1e-5)
