"""External numerics: correctionlib scale factors (per object, with a systematic), a compiled / numpy kernel declared
element-wise, the C math library, and an ONNX model. They are declared calls in the graph: recomputed per row under
the variations, listed (with their cost) by aks.explain.

Needs correctionlib for the scale factors and onnx + onnxruntime for the model (each part is skipped without them).

    python 07_external.py [--outdir example_out] [--events 100000] [--workers 1]
"""
import gzip
import json

import numpy as np

import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files


def write_muon_sf(path):
    """a correctionlib file: a muon ID scale factor in |eta| x pt bins, with a "syst" input (nominal / up / down)."""
    import correctionlib.schemav2 as cs
    edges = [[0.0, 0.9, 1.2, 2.1, 2.4], [15.0, 20.0, 30.0, 50.0, 1e4]]
    nominal = np.array([[0.97, 0.98, 0.99, 0.99], [0.96, 0.97, 0.98, 0.99], [0.95, 0.97, 0.98, 0.98],
                        [0.93, 0.95, 0.96, 0.97]])
    def table(values):
        return cs.MultiBinning(nodetype="multibinning", inputs=["abseta", "pt"], edges=edges,
                               content=[float(x) for x in values.ravel()], flow="clamp")
    sf = cs.Correction(
        name="muon_id_sf", version=1,
        inputs=[cs.Variable(name="abseta", type="real"), cs.Variable(name="pt", type="real"),
                cs.Variable(name="syst", type="string")],
        output=cs.Variable(name="sf", type="real"),
        data=cs.Category(nodetype="category", input="syst", content=[
            cs.CategoryItem(key=k, value=table(nominal + d)) for k, d in
            (("nominal", 0.0), ("up", 0.01), ("down", -0.01))]))
    with gzip.open(path, "wt") as f:
        json.dump(json.loads(cs.CorrectionSet(schema_version=2, corrections=[sf]).model_dump_json(exclude_unset=True)),
                  f)
    return path


def write_model(path):
    """an ONNX model: a logistic score of (mll, ptll), as a stand-in for a trained classifier."""
    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 2])
    y = helper.make_tensor_value_info("score", TensorProto.FLOAT, [None, 1])
    w = helper.make_tensor("w", TensorProto.FLOAT, [2, 1], [0.05, 0.04])
    b = helper.make_tensor("b", TensorProto.FLOAT, [1], [-5.0])
    nodes = [helper.make_node("MatMul", ["input", "w"], ["xw"]), helper.make_node("Add", ["xw", "b"], ["z"]),
             helper.make_node("Sigmoid", ["z"], ["score"])]
    onnx.save(helper.make_model(helper.make_graph(nodes, "score", [x], [y], [w, b]),
                                opset_imports=[helper.make_opsetid("", 13)]), path)
    return path


def smear(pt, rnd):
    """an element-wise kernel of flat numpy arrays (here numpy; typically C++ / numba / Cython): out[i] from the
    inputs' element i only, so akstream can call it on any subset of the objects."""
    return pt * (1.0 + 0.01 * np.sqrt(-2.0 * np.log(np.clip(rnd, 1e-12, 1.0))) * np.cos(2 * np.pi * rnd))


def main():
    args = arguments(__doc__.splitlines()[0])
    files = example_files(args.outdir, args.events)
    df = aks.read_root(files["DY"], step=50_000)
    df["Muon"] = df.Muon[df.Muon.tightId & (df.Muon.pt > 20) & (abs(df.Muon.eta) < 2.4)]

    # a kernel declared element-wise, on a per-object input (a pseudo-random number from the muon's own phi)
    smeared = aks.elementwise(smear)
    df.Muon["pt_smeared"] = smeared(df.Muon.pt, abs(np.sin(1e3 * df.Muon.phi)))
    # the C math library, element-wise (as C++ code computes it: the same bits on every CPU)
    df.Muon["rel"] = hep.libm.pow(df.Muon.pt_smeared / df.Muon.pt - 1.0, 2.0)

    df["weight"] = df.genWeight
    try:
        sf = aks.correction(write_muon_sf(f"{args.outdir}/muon_sf.json.gz"), "muon_id_sf")
        print("correction inputs:", sf.inputs)
        # per-object scale factors (jagged inputs are evaluated per muon), multiplied per event
        for syst in ("nominal", "up", "down"):
            df.Muon[f"sf_{syst}"] = sf(abs(df.Muon.eta), df.Muon.pt, syst)
        df["weight"] = df.genWeight * aks.prod(df.Muon.sf_nominal, axis=1)
        df.vary("weight", up=df.genWeight * aks.prod(df.Muon.sf_up, axis=1),
                down=df.genWeight * aks.prod(df.Muon.sf_down, axis=1), name="muon_id")
    except ImportError:
        print("(correctionlib not installed: no scale factors)")

    found, _, _, mll = hep.best_pair(df.Muon)
    df["mll"] = mll
    df["ptll"] = aks.fill_none((aks.p4(hep.nth(df.Muon, 0)) + aks.p4(hep.nth(df.Muon, 1))).pt, 0.0)
    z = df.filter(found & (abs(df.mll - 91.1876) < 15), name="Z")

    results = {"mll": aks.varied(z.hist("mll", (30, 76, 106), weight="weight")),
               "rel": z.hist(z.Muon.rel, (20, 0, 4e-4), weight="weight")}
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        # the model runs on stacked float32 inputs, only on the selected rows (and again, under a variation, only
        # on the rows whose inputs changed)
        z["score"] = aks.onnx(write_model(f"{args.outdir}/score.onnx"), [z.mll, z.ptll])
        results["score"] = z.hist("score", (20, 0, 1), weight="weight")
    except ImportError:
        print("(onnx / onnxruntime not installed: no model)")

    print(aks.explain(*results.values()).split("  opaque calls")[-1])  # the declared calls of the plan
    aks.compute(*results.values(), workers=args.workers)
    h = results["mll"].value
    print({k: round(v.sum().value) for k, v in h.items()})
    if "score" in results:
        print("score:", results["score"].value.values().round())


if __name__ == "__main__":
    main()
