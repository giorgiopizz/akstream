"""Writing and reading event tables: selected events and columns to ROOT (a TTree) and parquet, varied columns in
one file (as RDataFrame's Snapshot with fIncludeVariations), reading the outputs back, and converting to awkward,
numpy and pandas for work outside the streaming graph.

    python 06_snapshot.py [--outdir example_out] [--events 100000] [--workers 1]
"""
import numpy as np

import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files


def main():
    args = arguments(__doc__.splitlines()[0])
    files = example_files(args.outdir, args.events)
    df = aks.read_root(files["DY"], step=50_000)
    jet = ["Jet_pt", "Jet_mass"]
    df.vary(jet, up=[f"{c}_jesTotal_up" for c in jet], down=[f"{c}_jesTotal_down" for c in jet], name="jes")
    df["Muon"] = df.Muon[df.Muon.tightId & (df.Muon.pt > 20)]
    found, _, _, mll = hep.best_pair(df.Muon)
    df["mll"] = mll
    df["Jet"] = df.Jet[(df.Jet.pt > 30) & (abs(df.Jet.eta) < 4.7)]
    df["njet"] = aks.num(df.Jet.pt, axis=1)
    df["ht"] = aks.sum(df.Jet.pt, axis=1)
    z = df.filter(found & (abs(df.mll - 91.1876) < 15), name="Z")

    # a TTree of the selected events: plain columns, a whole collection, a collection with some fields only
    columns = ["event", "mll", "njet", "ht", "genWeight", "Muon", ("Jet", ["pt", "eta"])]
    out = z.to_root(f"{args.outdir}/skim.root", columns, compression="zstd:5")
    # events with a jet, every variation in one file: col__jes_up etc. where the variation can change the column,
    # passed (the nominal selection keeps the row) and passed__<v> where v can change the selection (here: the jet
    # energy scale moves jets across the pt threshold); the rows any variation selects
    zj = z.filter("njet >= 1", name="1 jet")
    varied = aks.varied(zj.to_root(f"{args.outdir}/skim_varied.root", ["event", "mll", "njet", "ht"]))
    results = [out, varied]
    try:
        import pyarrow  # noqa: F401
        results.append(z.to_parquet(f"{args.outdir}/skim.parquet", columns))
    except ImportError:
        print("(pyarrow not installed: no parquet output)")
    aks.compute(*results, workers=args.workers)
    # with workers > 1 each task writes its own part (skim_part0.root, ...): the value lists the files
    print("to_root:", out.value)
    skim_files, varied_files = out.value["files"], varied.value["files"]

    # reading back: akstream.root directly (arrays), or as a frame for more analysis
    t = aks.root.open(skim_files[0])["Events"]
    print(f"{t.num_entries} entries; branches {t.keys()}")
    print("types:", {k: t.typenames()[k] for k in ("mll", "nJet", "Jet_pt")})
    v = aks.root.open(varied_files[0])["Events"]
    print("varied file branches:", v.keys())
    a = v.arrays(["njet", "njet__jes_up", "passed", "passed__jes_up"])
    print(f"{len(a['njet'])} rows, {(~a['passed'] & a['passed__jes_up']).sum()} selected by jes:up only; njet changed "
          f"by jes:up on {(a['njet'] != a['njet__jes_up']).sum()} rows")

    skim = aks.read_root(skim_files)
    print("from the skim, a 2-jet count:", skim.filter("njet >= 2").count().value)
    if len(results) == 3:
        pq = aks.read_parquet(results[2].value["files"])
        print("parquet ht sum equal to ROOT:", np.isclose(pq.sum("ht").value, skim.sum("ht").value))

    # out of the streaming graph: the selected rows in memory (computed when called)
    table = z.to_awkward(["mll", "njet", "Muon"])
    x = z.to_numpy(["mll", "ht"])
    print(f"awkward: {len(table)} rows, fields {table.fields}; numpy: {x.shape}, mean mll {x[:, 0].mean():.2f}")
    try:
        print(z.to_pandas(["mll", "njet", "ht"]).describe().loc[["mean", "std"]])
    except ImportError:
        print("(pandas not installed)")
    # and back into a frame: everything works on it as on a file
    again = aks.from_arrays(table)
    print("from_arrays:", again.filter("njet == 0").count().value, "events with no jet")


if __name__ == "__main__":
    main()
