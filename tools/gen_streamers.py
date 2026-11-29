"""Generate akstream/cpp/streamerinfo.bin: the StreamerInfo record (a TList of TStreamerInfo) written into every file.

ROOT itself makes it: a file with a TTree of every leaf type akstream writes (TLeafO/B/S/I/L/F/D/C, a counter and a
jagged branch) and a TH1D, TH2D, TH3D and THnD (THnT<double>, with errors), whose list of TStreamerInfo is then
streamed again into a buffer that starts with KEYLEN bytes: the length of akstream's StreamerInfo key (a big TKey,
"TList" / "StreamerInfo" / "Doubly linked list"), so that the class references inside the record (byte offsets in the
key's buffer) are right where akstream writes it. Run with PyROOT (an LCG view): python tools/gen_streamers.py
"""
import array
import os
import sys
import tempfile

import ROOT

KEYLEN = 34 + (1 + 5) + (1 + 12) + (1 + 18)  # rootio::key_len("TList", "StreamerInfo", "Doubly linked list")


def main(out):
    tmp = os.path.join(tempfile.mkdtemp(), "s.root")
    f = ROOT.TFile(tmp, "RECREATE")
    t = ROOT.TTree("t", "")
    bufs = {}
    for letter, code in (("O", "b"), ("B", "b"), ("S", "h"), ("I", "i"), ("L", "q"), ("F", "f"), ("D", "d")):
        bufs[letter] = array.array(code, [0])
        t.Branch(f"x{letter}", bufs[letter], f"x{letter}/{letter}")
    n = array.array("i", [0])
    v = array.array("f", [0.0] * 10)
    t.Branch("n", n, "n/I")
    t.Branch("v", v, "v[n]/F")
    s = array.array("b", b"abc\x00")
    t.Branch("s", s, "s/C")
    t.Fill()
    h1 = ROOT.TH1D("h1", "", 2, 0, 1)
    h2 = ROOT.TH2D("h2", "", 2, 0, 1, 2, 0, 1)
    h3 = ROOT.TH3D("h3", "", 2, 0, 1, 2, 0, 1, 2, 0, 1)
    nb = array.array("i", [2, 2, 2, 2])
    lo = array.array("d", [0.0] * 4)
    hi = array.array("d", [1.0] * 4)
    hn = ROOT.THnD("hn", "", 4, nb, lo, hi)
    hn.Sumw2()
    for h in (h1, h2, h3):
        h.Sumw2()
        h.Write()
    hn.Write()
    f.Write()
    f.Close()
    f = ROOT.TFile.Open(tmp)
    infos = f.GetStreamerInfoList()
    names = [i.GetName() for i in infos]
    b = ROOT.TBufferFile(ROOT.TBuffer.kWrite, 1 << 20)
    b.WriteFastArray(bytes(KEYLEN), KEYLEN)  # the key header's place: offsets counted from the key start
    infos.Streamer(b)
    ROOT.gInterpreter.Declare('#include <fstream>\nvoid aks_dump(TBufferFile &b, const char *path, int skip) '
                              '{ std::ofstream(path, std::ios::binary).write(b.Buffer() + skip, b.Length() - skip); }')
    ROOT.aks_dump(b, out, KEYLEN)
    raw = open(out, "rb").read()
    print(f"{out}: {len(raw)} bytes, {len(names)} classes: {' '.join(names)}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "akstream", "cpp",
                                                            "streamerinfo.bin"))
