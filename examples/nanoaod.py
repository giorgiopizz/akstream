"""NanoAOD-like input files for the examples, written with akstream itself (no ROOT, no uproot).

Simulated ("DY") events are Z -> mu mu decays (Breit-Wigner mass, isotropic decay) with a few extra soft muons and
jets, the branches named and typed as in CMS NanoAOD (Muon_pt float32, nMuon int32 counters, ...), with what an
analysis skim adds: genWeight (+-1, some negative as in an NLO sample), Pileup_nTrueInt, and the jet energy scale
variations stored as branches (Jet_pt_jesTotal_up / _down, Jet_mass_jesTotal_up / _down). "data" files have no
generator branches and no variations.

    from nanoaod import example_files
    files = example_files("example_out")     # {"DY": [two files], "data": [one file]}, made once

    python nanoaod.py out.root 100000 [--data]
"""
import argparse
import os
import sys

import awkward as ak
import numpy as np

import akstream as aks

MZ, GZ, MMU = 91.1876, 2.4952, 0.1056584


def _z_decays(n, rng):
    """(pt, eta, phi, charge) of the two muons of n Z decays, shape (n, 2)."""
    m = np.clip(MZ + 0.5 * GZ * rng.standard_cauchy(n), 50.0, 200.0)
    pt, y, phi = rng.exponential(12.0, n) + 0.5, rng.normal(0.0, 1.6, n), rng.uniform(-np.pi, np.pi, n)
    mt = np.hypot(m, pt)
    big = np.stack([pt * np.cos(phi), pt * np.sin(phi), mt * np.sinh(y)], axis=1)  # the Z momentum
    e = mt * np.cosh(y)
    p = np.sqrt(m**2 / 4 - MMU**2)  # each muon's momentum in the Z rest frame, isotropic
    cos_t, phi_d = rng.uniform(-1, 1, n), rng.uniform(-np.pi, np.pi, n)
    sin_t = np.sqrt(1 - cos_t**2)
    rest = p[:, None] * np.stack([sin_t * np.cos(phi_d), sin_t * np.sin(phi_d), cos_t], axis=1)
    beta = big / e[:, None]
    gamma = e / m
    b2 = (beta**2).sum(axis=1)
    out = []
    for sign in (1.0, -1.0):  # boost +p and -p to the lab
        q = sign * rest
        bq = (beta * q).sum(axis=1)
        lab = q + (((gamma - 1) * bq / b2 + gamma * (m / 2))[:, None]) * beta
        mpt = np.hypot(lab[:, 0], lab[:, 1])
        out.append((mpt, np.arcsinh(lab[:, 2] / mpt), np.arctan2(lab[:, 1], lab[:, 0])))
    charge = np.where(rng.uniform(size=n) < 0.5, 1, -1)
    return (np.stack([out[0][0], out[1][0]], 1), np.stack([out[0][1], out[1][1]], 1),
            np.stack([out[0][2], out[1][2]], 1), np.stack([charge, -charge], 1))


def _jagged(counts, values):
    return ak.unflatten(values, counts)


def make_events(n, seed=1, data=False):
    """{branch or collection: array} of n NanoAOD-like events."""
    rng = np.random.default_rng(seed)
    # muons: the two of the Z decay plus a few soft ones, sorted by decreasing pt as in NanoAOD
    zpt, zeta, zphi, zq = _z_decays(n, rng)
    nsoft = rng.poisson(0.3, n)
    ns = int(nsoft.sum())
    soft_ev = np.repeat(np.arange(n), nsoft)
    ev = np.concatenate([np.repeat(np.arange(n), 2), soft_ev])
    pt = np.concatenate([zpt.ravel(), rng.exponential(6.0, ns) + 3.0])
    pt = pt * rng.normal(1.0, 0.015, len(pt))  # the detector resolution
    eta = np.concatenate([zeta.ravel(), rng.uniform(-2.4, 2.4, ns)])
    phi = np.concatenate([zphi.ravel(), rng.uniform(-np.pi, np.pi, ns)])
    q = np.concatenate([zq.ravel(), rng.choice([-1, 1], ns)])
    keep = np.abs(eta) < 2.4  # the muon acceptance
    order = np.lexsort((-pt, ev))[keep[np.lexsort((-pt, ev))]]
    nmu = np.bincount(ev[order], minlength=n)
    muon = ak.zip({
        "pt": _jagged(nmu, pt[order].astype(np.float32)),
        "eta": _jagged(nmu, eta[order].astype(np.float32)),
        "phi": _jagged(nmu, phi[order].astype(np.float32)),
        "mass": _jagged(nmu, np.full(len(order), MMU, np.float32)),
        "charge": _jagged(nmu, q[order].astype(np.int32)),
        "tightId": _jagged(nmu, rng.uniform(size=len(order)) < 0.96),
        "pfRelIso04_all": _jagged(nmu, rng.exponential(0.06, len(order)).astype(np.float32)),
    })
    # jets: a Poisson number, a falling pt spectrum, out to |eta| 4.7; 15 % of events have a jet on top of the
    # leading muon (a lepton reconstructed as a jet: what lepton-jet cleaning removes)
    njet = rng.poisson(1.8, n)
    nj = int(njet.sum())
    jpt = rng.exponential(35.0, nj) + 15.0
    jeta = rng.uniform(-4.7, 4.7, nj)
    jphi = rng.uniform(-np.pi, np.pi, nj)
    overlap = rng.uniform(size=n) < 0.15
    first = np.cumsum(njet) - njet  # index of each event's first jet
    o = overlap & (njet > 0)
    jeta[first[o]] = zeta[o, 0] + rng.normal(0, 0.05, o.sum())
    jphi[first[o]] = zphi[o, 0] + rng.normal(0, 0.05, o.sum())
    jev = np.repeat(np.arange(n), njet)
    jorder = np.lexsort((-jpt, jev))
    jpt, jeta, jphi = jpt[jorder], jeta[jorder], jphi[jorder]
    jmass = rng.exponential(6.0, nj) + 2.0
    jet = {
        "pt": jpt.astype(np.float32), "eta": jeta.astype(np.float32), "phi": jphi.astype(np.float32),
        "mass": jmass.astype(np.float32),
        "btagDeepFlavB": rng.beta(0.4, 3.0, nj).astype(np.float32),
        "jetId": np.where(rng.uniform(size=nj) < 0.97, 6, 0).astype(np.int32),
    }
    if not data:  # the jet energy scale uncertainty, larger forward, stored as branches as in a skim
        unc = 0.02 + 0.03 * np.abs(jeta) / 4.7
        for tag, sign in (("up", 1), ("down", -1)):
            jet[f"pt_jesTotal_{tag}"] = (jpt * (1 + sign * unc)).astype(np.float32)
            jet[f"mass_jesTotal_{tag}"] = (jmass * (1 + sign * unc)).astype(np.float32)
    out = {
        "run": np.full(n, 1 if not data else 380_000, np.uint32),
        "luminosityBlock": (np.arange(n) // 1000 + 1).astype(np.uint32),
        "event": np.arange(n, dtype=np.uint64) + 1,
        "HLT_IsoMu24": ak.to_numpy(ak.fill_none(ak.firsts(muon.pt), 0)) > 26,
        "PuppiMET_pt": rng.exponential(18.0, n).astype(np.float32),
        "PuppiMET_phi": rng.uniform(-np.pi, np.pi, n).astype(np.float32),
        "Muon": muon,
        "Jet": ak.zip({k: _jagged(njet, v) for k, v in jet.items()}),
    }
    if not data:
        out["genWeight"] = np.where(rng.uniform(size=n) < 0.84, 1.0, -1.0).astype(np.float32) * 2000.0
        out["Pileup_nTrueInt"] = rng.gamma(9.0, 5.0, n).astype(np.float32)
    return out


def make_file(path, n, seed=1, data=False):
    aks.root.write(path, make_events(n, seed, data), compression="zstd:3")
    return path


def example_files(outdir="example_out", events=100_000):
    """{"DY": [two simulated files], "data": [one file]} in `outdir`, made the first time."""
    os.makedirs(outdir, exist_ok=True)
    files = {"DY": [os.path.join(outdir, f"DY_{i}.root") for i in range(2)],
             "data": [os.path.join(outdir, "data_0.root")]}
    for i, path in enumerate(files["DY"]):
        if not os.path.exists(path):
            make_file(path, events, seed=1 + i)
    if not os.path.exists(files["data"][0]):
        make_file(files["data"][0], events, seed=100, data=True)
    return files


def arguments(description, **extra):
    """the command line of an example: --outdir (inputs and outputs), --events (per input file), --workers."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--outdir", default="example_out", help="where the inputs are made and the outputs written")
    p.add_argument("--events", type=int, default=100_000, help="events per input file (made once)")
    p.add_argument("--workers", type=int, default=1, help="processes for compute()")
    for name, default in extra.items():
        p.add_argument(f"--{name}", default=default)
    return p.parse_args()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path")
    p.add_argument("events", type=int, nargs="?", default=100_000)
    p.add_argument("--data", action="store_true")
    a = p.parse_args()
    make_file(a.path, a.events, data=a.data)
    print(f"wrote {a.events} events to {a.path}", file=sys.stderr)
