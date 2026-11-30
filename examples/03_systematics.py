"""Systematic variations (as RDataFrame's Vary): shape variations from branches stored in the files (jet energy scale)
and from expressions (a muon momentum scale), weight variations (pileup), varied histograms in one pass, written in
the layout a fit (combine) reads; aks.explain shows what each variation costs, validate=k checks the results.

    python 03_systematics.py [--outdir example_out] [--events 100000] [--workers 1]
"""
import numpy as np

import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files

# a pileup reweighting table (data / MC versus the true number of interactions) and its up / down versions
PU_X = np.arange(5, 100, 10, dtype=np.float64)
PU_W = np.array([0.6, 0.8, 1.0, 1.15, 1.2, 1.1, 0.95, 0.8, 0.7, 0.6])
PU_W_UP, PU_W_DOWN = PU_W * np.linspace(0.9, 1.1, 10), PU_W * np.linspace(1.1, 0.9, 10)


def pu_weight(n_true, table):
    """the weight of each event, interpolated in the table (np.interp on a lazy column is a lazy column; a binned
    lookup would be a correctionlib correction, see 07_external.py)."""
    return np.interp(n_true, PU_X, table)


def main():
    args = arguments(__doc__.splitlines()[0])
    df = aks.read_root(example_files(args.outdir, args.events)["DY"], step=50_000)

    # 1. declare the variations FIRST: what is computed from a varied column after this point varies too (selections,
    # sorts, collection replacements, results), as RDataFrame's Vary acts on the column as defined so far.
    # Stored variations: Jet_pt_jesTotal_up / _down replace Jet_pt (and the mass) together, one alternative per column
    jet = ["Jet_pt", "Jet_mass"]
    df.vary(jet, up=[f"{c}_jesTotal_up" for c in jet], down=[f"{c}_jesTotal_down" for c in jet], name="jes")
    # an expression as the alternative: a muon momentum scale of +-0.2 %
    df.vary("Muon_pt", up="Muon_pt * 1.002", down=df.Muon.pt * 0.998, name="muscale")
    # a weight variation: the event weight with the other pileup tables
    df["weight"] = df.genWeight * pu_weight(df.Pileup_nTrueInt, PU_W)
    df.vary("weight", up=df.genWeight * pu_weight(df.Pileup_nTrueInt, PU_W_UP),
            down=df.genWeight * pu_weight(df.Pileup_nTrueInt, PU_W_DOWN), name="pu")

    # 2. the analysis, written once: every step follows the variations it depends on
    df["Muon"] = df.Muon[df.Muon.tightId & (df.Muon.pfRelIso04_all < 0.15) & (df.Muon.pt > 20)]
    found, _, _, mll = hep.best_pair(df.Muon)
    df["mll"] = mll
    df["Jet"] = df.Jet[(df.Jet.pt > 30) & (abs(df.Jet.eta) < 4.7) & (df.Jet.jetId >= 2)]
    df["njet"] = aks.num(df.Jet.pt, axis=1)
    df["ht"] = aks.sum(df.Jet.pt, axis=1)
    z = df.filter(found & (abs(df.mll - 91.1876) < 15), name="Z")
    regions = {"0j": z.filter("njet == 0", name="0 jets"), "1j": z.filter("njet == 1", name="1 jet"),
               "2j": z.filter("njet >= 2", name="2+ jets")}

    # 3. varied results: the value is {"nominal": hist, "jes:up": hist, ...}, every variation that affects it
    histos = {}
    for region, frame in regions.items():
        for var, binning in {"mll": (30, 76, 106), "ht": [0, 30, 60, 100, 150, 250, 500]}.items():
            histos[region, var] = aks.varied(frame.hist(var, binning, weight="weight"))

    # what one pass will do, per variation (which rows each recomputes, where it is compared with nominal)
    print(aks.explain(*histos.values()).split("\n\n")[0])

    # validate=1: on the first chunk, also recompute every variation from scratch and check the histograms agree
    aks.compute(*histos.values(), workers=args.workers, validate=1)
    s = aks.last_stats
    print(f"{s['entries']:.0f} events: read {s['read']:.2f} s, nominal {s['nominal']:.2f} s, "
          f"{len(histos[('2j', 'ht')].value) - 1} variations {s['variations']:.2f} s")

    h = histos["2j", "ht"].value
    for name in sorted(h):  # the jet energy scale moves ht and the 2-jet category, the muon scale and pileup barely
        print(f"  2j ht {name:<14} {h[name].sum().value:14.0f}")

    # 4. the layout a combine datacard reads: <region>/<variable>/histo_<process>[_<variation>]
    path = f"{args.outdir}/systematics_histos.root"
    with aks.root.recreate(path) as f:
        for (region, var), result in histos.items():
            for name, hist in result.value.items():  # "jes:up" -> histo_DY_jesUp
                group, _, tag = name.partition(":")
                suffix = "" if name == "nominal" else f"_{group}{tag.capitalize()}"
                f[f"{region}/{var}/histo_DY{suffix}"] = hist
    print(f"wrote {len(aks.root.open(path).classnames())} objects to {path}")


if __name__ == "__main__":
    main()
