"""Quickstart: read NanoAOD-like files, select objects and events, fill histograms in one pass, print the cutflow,
write the histograms to a ROOT file and read them back.

    python 01_quickstart.py [--outdir example_out] [--events 100000] [--workers 1]
"""
import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files


def main():
    args = arguments(__doc__.splitlines()[0])
    files = example_files(args.outdir, args.events)

    # a lazy frame over the files: nothing is read yet, and only the branches the results need will be
    df = aks.read_root(files["DY"], "Events", step=50_000)

    # objects: replacing the collection selects every Muon_* field at once (nMuon follows)
    df["Muon"] = df.Muon[(df.Muon.pt > 15) & (abs(df.Muon.eta) < 2.4) & df.Muon.tightId
                         & (df.Muon.pfRelIso04_all < 0.15)]
    df["nmuon"] = aks.num(df.Muon.pt, axis=1)

    # events: named filters are the lines of the cutflow; conditions are lazy columns or expression strings
    sel = df.filter(df.HLT_IsoMu24, name="trigger")
    sel = sel.filter("nmuon >= 2", name="two muons")
    mu1, mu2 = hep.nth(sel.Muon, 0), hep.nth(sel.Muon, 1)  # the two leading muons, as records
    sel = sel.filter(mu1.charge != mu2.charge, name="opposite charge")

    # columns on the selected frame: 4-vectors are lazy too, computed only for what is used
    ll = aks.p4(hep.nth(sel.Muon, 0)) + aks.p4(hep.nth(sel.Muon, 1))
    sel["mll"], sel["ptll"], sel["etall"] = ll.mass, ll.pt, ll.eta
    z = sel.filter("70 < mll < 110", name="Z window")

    # results: histograms, a count, the cutflow, all filled in the same pass over the files
    h = z.hists({"mll": (40, 70, 110), "ptll": [0, 5, 10, 20, 30, 50, 100, 200], "etall": (20, -5, 5)},
                weight="genWeight")
    n = z.count()
    cutflow = z.report()
    aks.compute(*h.values(), n, cutflow, workers=args.workers)

    print(cutflow)  # a table: entries after each named filter, efficiency, cumulative efficiency
    print(f"{n.value} events in the Z window; mll peak bin: "
          f"{h['mll'].value.axes[0].centers[h['mll'].value.values().argmax()]:.1f} GeV")
    print(h["ptll"].value)  # a hist.Hist (Weight storage: sum of weights and of their squares)

    # write the histograms as ROOT TH1D (readable by ROOT, uproot, hadd), then read one back
    path = f"{args.outdir}/quickstart_histos.root"
    with aks.root.recreate(path) as f:
        for name, result in h.items():
            f[f"Z/{name}"] = result.value
    back = aks.root.open(path)["Z/mll"]
    print(f"{path}: {aks.root.open(path).keys()}, Z/mll is a {back.cls} with {back.to_hist().sum().value:.0f} "
          f"weighted entries")


if __name__ == "__main__":  # needed for workers > 1: they start new Python processes that import this file
    main()
