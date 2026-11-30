"""Objects: collections, object selection and cleaning, Z candidates, 4-vectors, VBF jet pairs, n-dimensional and
category histograms, and looking at a few rows.

    python 02_objects.py [--outdir example_out] [--events 100000]
"""
import numpy as np

import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files


def main():
    args = arguments(__doc__.splitlines()[0])
    df = aks.read_root(example_files(args.outdir, args.events)["DY"], step=50_000)

    # a collection is every Muon_* branch; df.Muon.pt is the column Muon_pt (also df["Muon", "pt"], df["Muon_pt"])
    print(df.Muon.fields)

    # new fields are new columns; a per-event value is broadcast to the objects
    df.Muon["is_good"] = df.Muon.tightId & (df.Muon.pfRelIso04_all < 0.15) & (df.Muon.pt > 15)
    df["Muon"] = df.Muon[df.Muon.is_good]

    # the Z candidate: the opposite-charge pair with the mass closest to the Z mass (a C++ kernel; one pass)
    found, i1, i2, mass = hep.best_pair(df.Muon, target=91.1876)
    df["mll"], df["i1"], df["i2"] = mass, i1, i2  # columns of df, so that the selection below has them
    z = df.filter(found, name="Z candidate")

    def muon(i):  # the 4-vector and charge of the muon at index i of each event (hep.pick: x[event, i[event]])
        p4 = aks.p4(*(hep.pick(z.Muon[f], i, 0.0) for f in ("pt", "eta", "phi", "mass")))
        return p4, hep.pick(z.Muon.charge, i, 0)

    (mu1, q1), (mu2, _) = muon(z.i1), muon(z.i2)

    # jets: ID, pt and eta cuts, then remove jets within Delta R < 0.4 of a selected muon
    jets = z.Jet[(z.Jet.jetId >= 2) & (z.Jet.pt > 25) & (abs(z.Jet.eta) < 4.7)]
    z["Jet"] = jets[hep.clean_dr(jets.eta, jets.phi, z.Muon.eta, z.Muon.phi, 0.4)]
    z["njet"] = aks.num(z.Jet.pt, axis=1)
    z["nbjet"] = aks.sum((z.Jet.btagDeepFlavB > 0.3) & (abs(z.Jet.eta) < 2.5), axis=1)
    z["ht"] = aks.sum(z.Jet.pt, axis=1)

    # 4-vectors: lazy, each component computed only if used; None where an object is missing
    ll = mu1 + mu2
    z["ptll"] = ll.pt
    z["cos_cs"] = aks.collins_soper(mu1, mu2, q1)[1]
    j1 = hep.nth(z.Jet, 0)  # the leading jet (None in events without jets)
    z["dphi_ll_j1"] = aks.fill_none(abs(hep.delta_phi(ll.phi, j1.phi)), -1.0)

    # VBF-like jet pairs: the pair with the largest invariant mass passing the cuts
    vbf_found, _, _, mjj, detajj = hep.max_mass_pair(z.Jet, min_mass=200, min_deta=2.0, min_lead_pt=30)
    z["mjj"], z["detajj"] = mjj, detajj
    vbf = z.filter(vbf_found, name="VBF pair")

    # plain awkward code on lazy columns works too: ak.* given lazy columns are lazy calls
    import awkward as ak
    z["max_abs_eta_jet"] = ak.fill_none(ak.max(abs(z.Jet.eta), axis=1), 0.0)

    results = {
        "mll": z.hist("mll", (40, 70, 110), weight="genWeight"),
        "njet": z.hist("njet", aks.IntCategory([0, 1, 2, 3, 4]), weight="genWeight"),  # 5+ in the overflow bin
        "ptll_vs_njet": z.hist(["ptll", "njet"], axes=[[0, 10, 30, 60, 200], aks.IntCategory([0, 1, 2])],
                               weight="genWeight"),
        "cos_cs": z.hist("cos_cs", (20, -1, 1), weight="genWeight"),
        "jet_pt": z.hist(z.Jet.pt, (30, 25, 325), weight="genWeight"),  # a jagged column: one entry per jet
        "mjj_detajj": vbf.hist(["mjj", "detajj"], axes=[(20, 200, 2200), (12, 2, 8)], weight="genWeight"),
        "cutflow": vbf.report(),
    }
    aks.compute(*results.values(), workers=args.workers)

    print(results["cutflow"])
    print("njet:", results["njet"].value.values().round(), "(0, 1, 2, 3, 4 jets)")
    print("ptll vs njet:\n", results["ptll_vs_njet"].value.values().round())
    print(f"VBF pairs: {results['mjj_detajj'].value.sum().value:.0f} weighted events, "
          f"mean jet pt {np.average(results['jet_pt'].value.axes[0].centers, weights=results['jet_pt'].value.values()):.1f} GeV")

    # a few rows, computed now on the first entries only (for looking, not for analysis)
    print(z.head(5, ["mll", "ptll", "njet", "ht", "max_abs_eta_jet"]))
    print(z.peek("Jet_pt", n=200)[:3])


if __name__ == "__main__":
    main()
