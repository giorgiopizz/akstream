"""Several samples: simulation normalised to a luminosity, data, sample-specific corrections and subsamples, and a
data / simulation comparison.

Two ways to write it:

A. one frame per sample (as one job per dataset of a batch analysis): the analysis is a function of the frame and of
   what the sample is, and Python `if`s decide which columns, weights and variations exist, so each sample's graph has
   only its own pieces (a data frame never reads the generator branches). Recommended when samples differ.
B. one frame over every sample (aks.read_samples): shared code, per-sample constants (cross section, is_data) as
   columns, results per sample. Every sample runs the same graph: a branch a sample lacks must be given as a constant
   of that sample (variations are the exception: one runs only on the samples whose files have its branches).

    python 04_samples.py [--outdir example_out] [--events 100000] [--workers 1]
"""
import numpy as np

import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files

LUMI = 50.0                  # /pb
XS = {"DY": 2000.0}          # pb
PTLL_X = np.array([0.0, 10.0, 20.0, 40.0, 80.0])
PTLL_W = np.array([1.04, 1.01, 0.97, 0.94, 0.92])  # a DY-only correction in ptll (as a data-driven reweighting)


def common(df):
    """the selection every sample shares: two good muons forming a Z candidate; jets."""
    df["Muon"] = df.Muon[df.Muon.tightId & (df.Muon.pfRelIso04_all < 0.15) & (df.Muon.pt > 20)]
    found, _, _, mll = hep.best_pair(df.Muon)
    df["mll"] = mll
    df["ptll"] = aks.fill_none((aks.p4(hep.nth(df.Muon, 0)) + aks.p4(hep.nth(df.Muon, 1))).pt, 0.0)
    df["Jet"] = df.Jet[(df.Jet.pt > 30) & (abs(df.Jet.eta) < 4.7) & (df.Jet.jetId >= 2)]
    df["njet"] = aks.num(df.Jet.pt, axis=1)
    return df.filter(df.HLT_IsoMu24 & found & (abs(df.mll - 91.1876) < 15), name="Z")


# ------------------------------------------------------------------------------------------------ A. a frame per sample
def analyse(files, sample, is_data):
    """{(subsample, variable): result} of one sample."""
    df = aks.read_root(files, step=50_000)
    if not is_data:
        # simulation only: the jet energy scale variation and the normalisation. df.sum inside an expression is
        # computed in the same pass (it only scales the histograms' weights: applied at the end)
        jet = ["Jet_pt", "Jet_mass"]
        df.vary(jet, up=[f"{c}_jesTotal_up" for c in jet], down=[f"{c}_jesTotal_down" for c in jet], name="jes")
        df["weight"] = df.genWeight * (XS[sample] * LUMI) / df.sum("genWeight")
    else:
        df["weight"] = 1.0
    z = common(df)
    if sample == "DY":  # a correction for this sample only: the other samples never compute it
        z["weight"] = z.weight * np.interp(z.ptll, PTLL_X, PTLL_W)
    # subsamples: parts of a sample filled separately in the same pass (e.g. by jet multiplicity, or a gen-level split)
    subsamples = {sample: None} if is_data else {f"{sample}_0j": "njet == 0", f"{sample}_1j": "njet >= 1"}
    out = {}
    for name, cut in subsamples.items():
        frame = z if cut is None else z.filter(cut)
        for var, binning in {"mll": (30, 76, 106), "njet": aks.IntCategory([0, 1, 2, 3])}.items():
            h = frame.hist(var, binning, weight="weight")
            out[name, var] = h if is_data else aks.varied(h)
    return out


# --------------------------------------------------------------------------------------- B. one frame, every sample
def analyse_together(files):
    df = aks.read_samples({
        "DY": {"files": files["DY"], "xs": XS["DY"], "is_data": False},
        # constants stand in for the branches data does not have
        "data": {"files": files["data"], "xs": 0.0, "is_data": True, "genWeight": 1.0},
    }, step=50_000)
    sumw = df.sum("genWeight")  # per sample: {"DY": ..., "data": ...}
    aks.compute(sumw)  # a first, cheap pass (genWeight only)
    w = 1.0
    for sample, xs in XS.items():  # every simulated sample: its own normalisation, data keeps 1
        w = aks.where(df.sample == sample, df.genWeight * (xs * LUMI / sumw.value[sample]), w)
    df["weight"] = w
    z = common(df)
    h = z.hist("mll", (30, 76, 106), weight="weight")
    aks.compute(h)
    return h.value  # {"DY": hist, "data": hist}


def main():
    args = arguments(__doc__.splitlines()[0])
    files = example_files(args.outdir, args.events)

    results = {}
    for sample, is_data in (("DY", False), ("data", True)):
        r = analyse(files[sample], sample, is_data)
        aks.compute(*r.values(), workers=args.workers)  # one pass per sample (one dataset per compute)
        results.update({k: v.value for k, v in r.items()})

    sim = results["DY_0j", "mll"]["nominal"] + results["DY_1j", "mll"]["nominal"]
    data = results["data", "mll"]
    print(f"data {data.sum().value:.0f} events, simulation {sim.sum().value:.0f}; per bin (data / simulation):")
    print(np.round(data.values() / sim.values(), 3))
    up = results["DY_0j", "njet"]["jes:up"] + results["DY_1j", "njet"]["jes:up"]
    nominal = results["DY_0j", "njet"]["nominal"] + results["DY_1j", "njet"]["nominal"]
    print("njet 0, 1, 2, 3 (simulation):", nominal.values().round(), "jes:up / nominal:",
          np.round(up.values() / nominal.values(), 3))

    together = analyse_together(files)
    print(f"read_samples: DY {together['DY'].sum().value:.0f}, data {together['data'].sum().value:.0f} events "
          f"(the same selection; B has no DY ptll correction)")


if __name__ == "__main__":
    main()
