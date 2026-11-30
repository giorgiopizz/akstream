"""Debugging with eager mode: every column is computed as soon as it is defined, on the first chunk of the input, so
errors raise on the line that causes them and printing a column shows its values. The graph is the one lazy mode
builds: the same code then runs over every file with compute().

    python 05_eager.py [--outdir example_out] [--events 100000]
    AKSTREAM_EAGER=1 python my_analysis.py      # the same for a whole script, without changing it
"""
import akstream as aks
from akstream import hep

from nanoaod import arguments, example_files


def build(df):
    df["Muon"] = df.Muon[df.Muon.tightId & (df.Muon.pt > 20)]
    df["nmuon"] = aks.num(df.Muon.pt, axis=1)
    z = df.filter(df.nmuon >= 2, name="two muons")
    z["mll"] = (aks.p4(hep.nth(z.Muon, 0)) + aks.p4(hep.nth(z.Muon, 1))).mass
    return z


def main():
    args = arguments(__doc__.splitlines()[0])
    files = example_files(args.outdir, args.events)

    with aks.eager(entries=20_000):  # the first 20000 entries (default: the whole first chunk)
        df = aks.read_root(files["DY"], step=50_000)
        z = build(df)
        print(z)        # the frame: its rows on the eager chunk
        print(z.mll)    # a column: its values
        print("first values:", aks.value(z.mll)[:5])  # numpy / awkward arrays (aks.value works without eager too)

        # a mistake raises here, on its line, with a note naming the chunk; in lazy mode it would raise in compute()
        try:
            z["bad"] = z.Muon.pt + z.Jet.pt  # muons and jets: different numbers of objects per event
        except Exception as err:  # noqa: BLE001
            print(f"caught at definition: {type(err).__name__}: {str(err).splitlines()[0][:100]}")
            for note in getattr(err, "__notes__", []):
                if note.startswith("akstream"):
                    print("  note:", note)

        # variations: nominal values by default, one variation on request
        df.vary("Muon_pt", up="Muon_pt * 1.01", name="muscale")
        z2 = build(df)
        print("mll under muscale:up:", aks.value(z2.mll, variation="muscale:up")[:3])

    # eager mode off: the same code, over every file
    df = aks.read_root(files["DY"], step=50_000)
    h = build(df).hist("mll", (40, 70, 110))
    print(f"lazy run: {h.value.sum().value:.0f} entries")


if __name__ == "__main__":
    main()
