"""akstream.root: the C++ ROOT reader / writer against uproot (and ROOT itself where PyROOT is available). Reading:
every dtype, x[k], jagged x[n], std::vector, strings, every codec, ranges that cut baskets, a subdirectory, a file over
HTTP; writing: the same types, records as collections, several clusters (and empty ones), read back by uproot,
akstream.root and ROOT; the errors (a missing file / tree / branch, an unreadable branch, a corrupted basket)."""
import http.server
import os
import threading

import awkward as ak
import numpy as np
import pytest
import uproot

import akstream as aks
from akstream import root

DTYPES = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float32", "float64"]
CODECS = ["none", "zlib:1", "lzma:6", "lz4", "zstd:5"]
UPROOT_CODECS = {"none": uproot.ZLIB(0), "zlib:1": uproot.ZLIB(1), "lzma:6": uproot.LZMA(6), "lz4": uproot.LZ4(4),
                 "zstd:5": uproot.ZSTD(5)}


def _data(n, seed):
    r = np.random.default_rng(seed)
    d = {}
    for t in DTYPES:
        if t == "bool":
            d[f"s_{t}"] = r.integers(0, 2, n).astype(bool)
        elif t.startswith("float"):
            d[f"s_{t}"] = r.normal(size=n).astype(t)
        else:
            info = np.iinfo(t)
            d[f"s_{t}"] = r.integers(info.min, info.max, n, dtype=t, endpoint=True)
    d["arr3"] = r.normal(size=(n, 3)).astype("f4")
    counts = r.integers(0, 6, n)
    m = int(counts.sum())
    d["Jet"] = ak.zip({"pt": ak.unflatten(r.exponential(30, m).astype("f4"), counts),
                       "id": ak.unflatten(r.integers(0, 7, m).astype("u1"), counts),
                       "ok": ak.unflatten(r.integers(0, 2, m).astype(bool), counts)})
    c2 = r.integers(0, 3, n)
    d["w"] = ak.unflatten(r.normal(size=int(c2.sum())), c2)
    return d


def _concat(chunks):
    return {k: (np.concatenate([c[k] for c in chunks]) if isinstance(chunks[0][k], np.ndarray)
                else ak.concatenate([c[k] for c in chunks])) for k in chunks[0]}


def _same(got, want):
    if isinstance(want, np.ndarray):
        return isinstance(got, np.ndarray) and got.dtype == want.dtype and got.shape == want.shape and \
            np.array_equal(got, want)
    return str(got.type) == str(want.type) and ak.array_equal(got, want)


def _uproot_file(path, codec, sizes=(1000, 1000, 357)):
    chunks = [_data(n, s) for s, n in enumerate(sizes)]
    with uproot.recreate(path, compression=UPROOT_CODECS[codec]) as f:
        # a TTree (f[name] = data would be an RNTuple in uproot >= 5.7), one basket per chunk
        f.mktree("Events", {k: (v.type.content if isinstance(v, ak.Array) else
                                v.dtype.type if v.ndim == 1 else np.dtype((v.dtype, v.shape[1:])))
                            for k, v in chunks[0].items()})
        for c in chunks:
            f["Events"].extend(c)
    return _concat(chunks)


@pytest.mark.parametrize("codec", CODECS)
def test_read_uproot_files(tmp_path, codec):
    path = str(tmp_path / "u.root")
    full = _uproot_file(path, codec)
    t = root.open(path)["Events"]
    u = uproot.open(path)["Events"]
    assert t.num_entries == u.num_entries == len(full["s_int32"])
    assert t.typenames()["arr3"] == "float32[3]" and t.typenames()["Jet_pt"] == "var * float32"
    names = t.keys()
    assert set(names) == set(u.keys())
    n = t.num_entries
    for s, e in [(0, n), (123, n - 77), (999, 1001), (n, n), (-10, None)]:
        ours = t.arrays(names, s, e)
        theirs = u.arrays(names, entry_start=s, entry_stop=e, library="ak", how=dict)
        for b in names:
            want = theirs[b]
            if not t.is_jagged(b):
                want = ak.to_numpy(want)
            assert _same(ours[b], want), (b, s, e)
            if t.is_jagged(b):  # offsets from 0, as uproot's
                assert np.asarray(ak.to_layout(ours[b]).offsets)[0] == 0


def test_read_std_vector_and_subdirectory():
    """files written by ROOT itself (rootrs's test files: std::vector branches, a tree in a subdirectory, each codec)."""
    data = os.path.expanduser("~/code/rootrs/tests/data")
    files = [os.path.join(data, f"root_{c}.root") for c in (0, 101, 209, 404, 505)]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        pytest.skip("no ROOT-written test files")
    for path in files:
        t = root.open(path)["dir/t"]
        u = uproot.open(path)["dir/t"]
        assert any(r.startswith("var") for r in t.typenames().values())
        for b in t.keys():
            want = u[b].array(library="ak")
            got = t.array(b)
            assert _same(got, want if t.is_jagged(b) else ak.to_numpy(want)), (path, b)


@pytest.mark.parametrize("codec", CODECS)
def test_write_round_trip(tmp_path, codec):
    path = str(tmp_path / "w.root")
    chunks = [_data(n, s) for s, n in enumerate([1000, 1000, 357, 0, 1])]
    words = ["DY", "VBF", "", "x" * 300, "ttbar"]
    for k, c in enumerate(chunks):
        c["sample"] = ak.Array([words[(k + i) % len(words)] for i in range(len(c["s_int32"]))])
    with root.TreeWriter(path, "Events", compression=codec) as w:
        for c in chunks:
            w.extend(c)
        assert w.entries == 2358
    full = _concat(chunks)
    u = uproot.open(path)["Events"]
    t = root.open(path)["Events"]
    assert t.num_entries == u.num_entries == 2358
    assert t.keys() == u.keys()  # the counter before its collection, in the order given
    for k, v in full.items():
        if k == "Jet":
            for f in v.fields:
                assert _same(t.array(f"Jet_{f}"), v[f]) and _same(u[f"Jet_{f}"].array(), v[f])
            assert _same(t.array("nJet"), ak.to_numpy(ak.num(v)).astype(np.int32))
        elif k == "sample":
            assert t.typenames()["sample"] == "string" and u["sample"].interpretation.__class__.__name__ == "AsStrings"
            assert t.array("sample").tolist() == u["sample"].array(library="np").tolist() == v.tolist()
        elif isinstance(v, np.ndarray):
            assert _same(t.array(k), v) and _same(u[k].array(library="np"), v), k
        else:
            assert _same(t.array(k), v) and _same(u[k].array(), v), k
    assert u["Jet_pt"].title == "Jet_pt[nJet]/F" and u["nJet"].title == "nJet/I"
    # one basket per branch per non-empty extend
    assert t.branch_info("s_int32")["basket_entry"] == [0, 1000, 2000, 2357]


@pytest.mark.parametrize("codec", CODECS)
def test_written_files_read_by_root(tmp_path, codec):
    """ROOT reads what akstream.root writes (and checks the LZ4 checksums)."""
    ROOT = pytest.importorskip("ROOT")
    path = str(tmp_path / "w.root")
    chunks = [_data(n, s) for s, n in enumerate([1000, 357, 1])]
    for c in chunks:
        c["sample"] = ak.Array(["DY" if i % 3 else "x" * 300 for i in range(len(c["s_int32"]))])
    with root.TreeWriter(path, compression=codec) as w:
        for c in chunks:
            w.extend(c)
    full = _concat(chunks)
    f = ROOT.TFile.Open(path)
    tr = f.Get("Events")
    assert tr.GetEntries() == 1358
    it = tr.GetClusterIterator(0)
    bounds = [it()]
    while bounds[-1] < 1358:
        bounds.append(it())
    assert bounds == [0, 1000, 1357, 1358]  # the clusters as extended
    pt, njet, samples = ak.to_list(full["Jet"].pt), ak.to_numpy(ak.num(full["Jet"])), full["sample"].tolist()
    for i in range(1358):
        tr.GetEntry(i)
        assert tr.nJet == njet[i]
        assert [tr.Jet_pt[j] for j in range(tr.nJet)] == pytest.approx(pt[i], rel=0, abs=0)
        assert tr.GetLeaf("sample").GetValueString() == samples[i]
        assert tr.s_uint64 == int(full["s_uint64"][i]) and tr.s_float64 == float(full["s_float64"][i])
        assert bool(tr.s_bool) == bool(full["s_bool"][i])
    rdf = ROOT.RDataFrame("Events", path).AsNumpy(["s_int16", "s_float32"])
    np.testing.assert_array_equal(rdf["s_int16"], full["s_int16"])
    np.testing.assert_array_equal(rdf["s_float32"], full["s_float32"])


def test_write_records_of_flat_fields_and_counter_replacement(tmp_path):
    path = str(tmp_path / "w.root")
    n = 50
    mu = ak.zip({"pt": np.arange(n, dtype="f4"), "q": np.ones(n, "i1")})
    jets = ak.zip({"pt": ak.unflatten(np.arange(2 * n, dtype="f4"), 2)})
    with root.TreeWriter(path) as w:
        w.extend({"nJet": np.full(n, 7, "i4"), "mu": mu, "Jet": jets})  # the counter wins over the given nJet
    t = root.open(path)["Events"]
    assert t.keys() == ["mu_pt", "mu_q", "nJet", "Jet_pt"]
    np.testing.assert_array_equal(t.array("nJet"), np.full(n, 2))
    np.testing.assert_array_equal(t.array("mu_q"), np.ones(n, "i1"))


def test_write_errors(tmp_path):
    path = str(tmp_path / "w.root")
    with pytest.raises(TypeError, match="missing values"):
        root.write(path, {"x": ak.Array([1.0, None])})
    with pytest.raises(TypeError, match="cannot be written"):
        root.write(path, {"x": np.zeros(3, "f2")})
    with pytest.raises(ValueError, match="same lists"):
        root.write(path, {"J": ak.zip({"a": ak.Array([[1], [2]]), "b": ak.Array([[1, 2], [3]])}, depth_limit=1)})
    with pytest.raises(ValueError, match="different lengths"):
        root.write(path, {"x": np.zeros(3), "y": np.zeros(4)})


def test_compression_specs():
    assert root.compression(None) == ("zlib", 1)
    assert root.compression("zstd") == ("zstd", 5) and root.compression("lzma:9") == ("lzma", 9)
    assert root.compression(505) == ("zstd", 5) and root.compression(209) == ("lzma", 9) and root.compression(0) == ("none", 0)
    assert root.compression(("lz4", 4)) == ("lz4", 4)
    assert root.compression(uproot.ZSTD(3)) == ("zstd", 3) and root.compression(uproot.ZLIB(4)) == ("zlib", 4)
    with pytest.raises(ValueError):
        root.compression("snappy")


def test_read_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        root.open(str(tmp_path / "nope.root"))
    path = str(tmp_path / "u.root")
    _uproot_file(path, "zlib:1", sizes=(100,))
    f = root.open(path)
    with pytest.raises(KeyError, match="no object named"):
        f["Nope"]
    t = f["Events"]
    with pytest.raises(KeyError, match="no branch named"):
        t.arrays(["nope"])
    not_root = tmp_path / "x.root"
    not_root.write_bytes(b"hello" * 100)
    with pytest.raises(OSError, match="not a ROOT file"):
        root.open(str(not_root))
    # a truncated file: the baskets past its end
    raw = open(path, "rb").read()
    cut = tmp_path / "cut.root"
    cut.write_bytes(raw[:len(raw) // 2])
    with pytest.raises(OSError):
        tc = root.open(str(cut))["Events"]
        tc.arrays(tc.keys())
    # a corrupted basket key (random doubles do not compress: their basket is stored raw, its bytes are just values)
    seek = root.open(path)["Events"].branch_info("s_float64")["basket_seek"][0]
    bad = bytearray(raw)
    bad[seek:seek + 4] = b"\x00\x00\x00\x07"
    (tmp_path / "bad.root").write_bytes(bytes(bad))
    with pytest.raises(OSError, match="corrupt basket key"):
        root.open(str(tmp_path / "bad.root"))["Events"].array("s_float64")
    # a corrupted compressed payload
    path2 = str(tmp_path / "z.root")
    root.write(path2, {"x": np.zeros(10000)}, compression="zlib:1")
    seek = root.open(path2)["Events"].branch_info("x")["basket_seek"][0]
    raw2 = bytearray(open(path2, "rb").read())
    raw2[seek + 80:seek + 120] = b"\xff" * 40
    (tmp_path / "z2.root").write_bytes(bytes(raw2))
    with pytest.raises(OSError, match="zlib"):
        root.open(str(tmp_path / "z2.root"))["Events"].array("x")


def test_unsupported_branch_reason(tmp_path):
    """a leaf list (a/F:b/I) is listed with the reason, raises when read, and does not stop read_root from reading the
    other branches."""
    ROOT = pytest.importorskip("ROOT")
    path = str(tmp_path / "ll.root")
    f = ROOT.TFile(path, "RECREATE")
    tr = ROOT.TTree("Events", "")
    x = np.zeros(1, "f8")
    pair = np.zeros(2, "f4")
    tr.Branch("x", x, "x/D")
    tr.Branch("pair", pair, "a/F:b/F")
    for i in range(10):
        x[0], pair[0], pair[1] = i, 2 * i, 3 * i
        tr.Fill()
    f.Write()
    f.Close()
    t = root.open(path)["Events"]
    assert t.typenames()["x"] == "float64" and t.typenames()["pair"].startswith("unsupported: 2 leaves")
    with pytest.raises(OSError, match="pair cannot be read: 2 leaves"):
        t.array("pair")
    assert aks.read_root(path).sum("x").value == 45.0


class _Server:
    def __init__(self, path):
        data = open(path, "rb").read()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()

            def do_GET(self):
                if self.path == "/moved.root":
                    self.send_response(302)
                    self.send_header("Location", "/f.root")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                a, b = (int(x) for x in self.headers["Range"].split("=")[1].split("-"))
                body = data[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


def test_read_over_http(tmp_path):
    path = str(tmp_path / "u.root")
    _uproot_file(path, "zstd:5")
    s = _Server(path)
    try:
        local = root.open(path)["Events"]
        for url in (f"{s.url}/f.root", f"{s.url}/moved.root"):
            t = root.open(url, timeout=10)["Events"]
            assert t.num_entries == local.num_entries
            got, want = t.arrays(None, 100, 2000), local.arrays(None, 100, 2000)
            for b in want:
                assert _same(got[b], want[b]), b
    finally:
        s.httpd.shutdown()
    with pytest.raises(OSError, match="https is not supported"):
        root.open("https://127.0.0.1:1/x.root")


def test_threads_give_the_same_arrays(tmp_path):
    path = str(tmp_path / "u.root")
    _uproot_file(path, "lz4", sizes=(700, 700, 700, 700))
    t = root.open(path)["Events"]
    one, four = t.arrays(None, 50, 2750, threads=1), t.arrays(None, 50, 2750, threads=4)
    for b in one:
        assert _same(four[b], one[b])


def test_to_root_reads_back_in_akstream(tmp_path):
    """a frame written with to_root (collections, a selection) read back by read_root: the same columns."""
    path = str(tmp_path / "u.root")
    full = _uproot_file(path, "zlib:1")
    df = aks.read_root(path, step=700)
    sel = df[df.s_float32 > 0]
    out = sel.to_root(str(tmp_path / "o.root"), ["s_float32", "Jet", "w"]).value
    back = aks.root.open(out["files"][0])["Events"]
    keep = full["s_float32"] > 0
    np.testing.assert_array_equal(back.array("s_float32"), full["s_float32"][keep])
    assert ak.array_equal(back.array("Jet_pt"), full["Jet"].pt[keep])
    assert ak.array_equal(back.array("w"), full["w"][keep]) and back.keys()[:2] == ["s_float32", "nJet"]
