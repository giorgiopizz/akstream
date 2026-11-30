"""Remote files over root:// (XRootD): CMS open data, readable without credentials. akstream reads with the XRootD
client of the xrootd Python package (installed with akstream; in an LCG view or a conda environment, the one already
there); Kerberos, X509 proxies and tokens work as for xrdcp from the same environment.

Shown: a timeout per request, replicas of a file (the first that answers is used), a strategy for chunks that
cannot be read, and the records of the failed chunks for a later run. Needs network access.

    python 08_remote.py [--events 100000 (entries read)] [--workers 2]
"""
import json

import akstream as aks
from akstream import hep

from nanoaod import arguments

OPEN_DATA = ("/eos/opendata/cms/Run2016H/DoubleMuon/NANOAOD/UL2016_MiniAODv2_NanoAODv9-v1/2510000/"
             "127C2975-1B1C-A046-AABF-62B77E757A86.root")


def main():
    args = arguments(__doc__.splitlines()[0])
    files = [[  # replicas of one file: a dead server first, to show the failover (it costs the client's connection
        # retries, ~10 s, once per process; the first URL names the file in records and outputs)
        "root://localhost:1//" + OPEN_DATA,
        "root://eospublic.cern.ch//" + OPEN_DATA,
    ]]
    df = aks.read_root(files, step=100_000, entry_stop=args.events, timeout=10, remote_strategy="retry",
                       retries=2, retry_delay=5)
    df["Muon"] = df.Muon[(df.Muon.pt > 20) & (abs(df.Muon.eta) < 2.4) & df.Muon.tightId
                         & (df.Muon.pfRelIso04_all < 0.15)]
    found, _, _, mll = hep.best_pair(df.Muon)
    df["mll"] = mll
    z = df.filter(found, name="opposite-charge pair")
    h = z.hist("mll", (60, 60, 120))
    aks.compute(h, workers=args.workers)
    values = h.value.values()
    print(f"{aks.last_stats['entries']:.0f} events read in {aks.last_stats['wall']:.1f} s; "
          f"{values.sum():.0f} dimuon pairs in 60-120 GeV, peak at "
          f"{h.value.axes[0].centers[values.argmax()]:.1f} GeV")

    # chunks that could not be read after every replica and retry: skipped, listed here; a list of these records is
    # a valid `files` argument, so a later run can process exactly them and add its histograms
    if aks.last_failed:
        json.dump(aks.last_failed, open(f"{args.outdir}/failed_chunks.json", "w"))
        print(f"{len(aks.last_failed)} chunks not read: written to {args.outdir}/failed_chunks.json")


if __name__ == "__main__":
    main()
