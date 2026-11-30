"""ROOT files: TTree reading and writing in C++ (akstream._core.io, ported from rootrs), with no ROOT and no uproot.

    with aks.root.open("nano.root") as f:          # local, http://, or root:// (the XRootD client, see _remote)
        t = f["Events"]                             # or "dir/tree;2"
        t.num_entries, t.keys(), t.typenames()      # {"Muon_pt": "var * float32", ...}
        a = t.arrays(["nMuon", "Muon_pt"], entry_start=0, entry_stop=100_000)
        a["nMuon"]                                  # numpy
        a["Muon_pt"]                                # awkward (ListOffsetArray of int64 offsets from 0 + NumpyArray)

    with aks.root.TreeWriter("out.root", "Events", compression="zstd:5") as w:
        w.extend({"MET_pt": met, "Jet": ak.zip({"pt": pt, "eta": eta})})   # nJet + Jet_pt[nJet], Jet_eta[nJet]

Readable: scalar branches of numbers and bool, fixed-size arrays x[k] (shape (n, k)), jagged x[n] (NanoAOD) and
std::vector / RVec of numbers, TLeafC strings; zlib, LZMA, LZ4, ZSTD and uncompressed baskets. Not readable: leaf lists,
Double32_t / Float16_t, split classes and other object branches (keys() lists them; typenames() gives the reason).

Written as uproot's mktree + extend do: numbers and bool as scalars, (n, k) arrays as x[k], lists of numbers as x[nx]
with an int32 counter nx, records as one branch per field (field_name(name, field), X_field by default), their lists
sharing the counter nX, strings as TLeafC; each extend() is one cluster (one basket per branch).
"""
import builtins
import ctypes
import importlib
import os
import re
import threading

import awkward as ak
import numpy as np

from ._core import io as _root
from . import layouts as L

_REMOTE = ("root://", "roots://", "xroot://")
_XRDCL_MAJOR = {"3": 5, "6": 6}  # libXrdCl.so.<soname> -> XRootD major version (= the plugin akstream._xrootd<v>)
_xrootd = {}
_xrootd_lock = threading.Lock()


def _loaded_xrdcl():
    """the path of the libXrdCl mapped into this process, or None."""
    with builtins.open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) == 6 and re.match(r"libXrdCl\.so\.\d", os.path.basename(parts[5].strip())):
                return parts[5].strip()
    return None


def _remote(url):
    """the capsule of the root:// C table (cpp/remote_abi.h) of akstream._xrootd5 / _xrootd6, loaded once.

    The XRootD client is the one already in the process (ROOT, uproot), else $AKSTREAM_XRDCL (a path to
    libXrdCl.so.N), else the one of the xrootd Python package (a dependency of akstream: pip's own copy, or the one of
    an LCG view or a conda environment). It is promoted to the global symbol scope, where the plugin of its
    major version, which is not linked to it, finds its symbols: one client per process, whatever loads it."""
    with _xrootd_lock:
        if "table" not in _xrootd:
            _xrootd["table"] = _load_xrootd(url)
        return _xrootd["table"]


def _load_xrootd(url):
    path = _loaded_xrdcl()
    if path is None and not os.environ.get("AKSTREAM_XRDCL"):
        try:
            import pyxrootd.client  # noqa: F401 (the bindings of the xrootd package load their libXrdCl)
        except ImportError as err:
            raise OSError(f"{url}: root:// needs the XRootD client of the xrootd Python package (pip install "
                          f"xrootd, or an LCG view), or AKSTREAM_XRDCL=/path/to/libXrdCl.so.N") from err
        path = _loaded_xrdcl()
    if path is None:
        path = os.environ.get("AKSTREAM_XRDCL")
        if not path:
            raise OSError(f"{url}: the xrootd Python package loaded no libXrdCl; set "
                          f"AKSTREAM_XRDCL=/path/to/libXrdCl.so.N")
        try:
            ctypes.CDLL(path, mode=os.RTLD_GLOBAL)
        except OSError as err:
            raise OSError(f"{url}: AKSTREAM_XRDCL={path}: {err}") from err
    else:
        ctypes.CDLL(path, mode=os.RTLD_GLOBAL | os.RTLD_NOLOAD)  # already loaded: its symbols made global
    m = re.match(r"libXrdCl\.so\.(\d+)", os.path.basename(os.path.realpath(path)))
    major = _XRDCL_MAJOR.get(m.group(1)) if m else None
    if major is None:
        raise OSError(f"{url}: {path} is not the XRootD client of XRootD 5 or 6 (libXrdCl.so.3 / .6)")
    return importlib.import_module(f"akstream._xrootd{major}").table()


def open(url, timeout=None):  # noqa: A001 (the module's verb, as uproot.open)
    """the ROOT file at `url` (a path, file://, http://, root://); timeout: seconds per request to a server (None: no
    limit for http://, XRootD's default for root://)."""
    return File(url, timeout)


class File:
    def __init__(self, url, timeout=None):
        url = os.fspath(url) if isinstance(url, os.PathLike) else str(url)
        remote = _remote(url) if url.startswith(_REMOTE) else None
        self.url = url
        self._f = _root.File(url, -1.0 if timeout is None else float(timeout), remote)

    def _items(self, path="", recursive=True):
        out = []
        for name, cycle, cls in self._file().dir_keys(path):
            full = f"{path}/{name}" if path else name
            out.append((f"{full};{cycle}", cls))
            if recursive and cls.startswith("TDirectory"):
                out.extend(self._items(full, recursive))
        return out

    def _file(self):
        if self._f is None:
            raise ValueError(f"{self.url}: the file is closed")
        return self._f

    def keys(self, recursive=True):
        """the object paths, as dir/name;cycle (with recursive, those inside the subdirectories too)."""
        return [k for k, _ in self._items("", recursive)]

    def classnames(self, recursive=True):
        """{dir/name;cycle: class name}"""
        return dict(self._items("", recursive))

    def classname(self, path):
        return self._file().classname(path)

    def __contains__(self, path):
        try:
            self._file().classname(path)
        except KeyError:
            return False
        return True

    def __getitem__(self, path):
        """a TTree (Tree), a histogram (Hist: TH1 / TH2 / TH3 of any content type, THnT) or a directory (Directory)."""
        cls = self._file().classname(path)
        if cls == "TTree":
            return Tree(self, path)
        if cls.startswith("TDirectory"):
            return Directory(self, path)
        if cls.startswith(("TH1", "TH2", "TH3", "THnT<")) and not cls.startswith(("TH1K", "TH2Poly")):
            return Hist._read(self._file().read_hist(path))
        raise TypeError(f"{self.url}: {path!r} is a {cls}: akstream.root reads TTrees and TH1 / TH2 / TH3 / THnT "
                        f"histograms")

    def close(self):
        self._f = None  # the mapping / connection goes with the last tree read from it

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Directory:
    """a subdirectory of a File: keys(), [name] as File's, relative to it."""

    def __init__(self, file, path):
        self.file, self.path = file, path.split(";")[0].strip("/")

    def keys(self, recursive=True):
        n = len(self.path) + 1
        return [k[n:] for k, _ in self.file._items(self.path, recursive)]

    def classnames(self, recursive=True):
        n = len(self.path) + 1
        return {k[n:]: c for k, c in self.file._items(self.path, recursive)}

    def __getitem__(self, name):
        return self.file[f"{self.path}/{name}"]

    def __contains__(self, name):
        return f"{self.path}/{name}" in self.file


def _wrap(offsets, content, string=False):
    if string:
        chars = ak.contents.NumpyArray(content, parameters={"__array__": "char"})
        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), chars, parameters={"__array__": "string"}))
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), ak.contents.NumpyArray(content)))


class Tree:
    def __init__(self, file, name):
        self.file = file
        self._t = _root.Tree(file._f, name)
        self.name = self._t.name
        self.num_entries = self._t.num_entries
        # name -> (dtype (np.dtype, "string" or None), jagged, inner, reason)
        self._branches = {}
        for b, dtype, jagged, inner, reason in self._t.branches():
            if b not in self._branches:
                d = None if dtype is None else ("string" if dtype == "string" else np.dtype(dtype))
                self._branches[b] = (d, jagged, inner, reason)

    def keys(self):
        return list(self._branches)

    def __contains__(self, name):
        return name in self._branches

    def __len__(self):
        return self.num_entries

    def dtype(self, name):
        """the numpy dtype of a branch's numbers ("string" for strings), None when it cannot be read."""
        return self._branches[name][0]

    def is_jagged(self, name):
        """one list per entry (x[n], std::vector, strings)."""
        return self._branches[name][1]

    def typenames(self):
        """{branch: "float32" / "float32[3]" / "var * float32" / "string" / "unsupported: <reason>"}"""
        out = {}
        for b, (d, jagged, inner, reason) in self._branches.items():
            if d is None:
                out[b] = f"unsupported: {reason}"
            elif d == "string":
                out[b] = "string"
            else:
                out[b] = f"var * {d}" if jagged else (str(d) if inner == 1 else f"{d}[{inner}]")
        return out

    def branch_info(self, name):
        return self._t.branch_info(name)

    def arrays(self, names=None, entry_start=None, entry_stop=None, threads=0, library="ak"):
        """{branch: array} over entries [entry_start, entry_stop) (negative: from the end): numpy for flat branches,
        awkward for jagged ones (library="np": (offsets, content) numpy pairs instead). threads: decompression threads
        (0 / 1: this one)."""
        names = list(self._branches) if names is None else list(names)
        start = 0 if entry_start is None else int(entry_start)
        stop = self.num_entries if entry_stop is None else int(entry_stop)
        out = {}
        for b, a in zip(names, self._t.arrays(names, start, stop, int(threads or 0))):
            if isinstance(a, tuple):
                a = a if library == "np" else _wrap(*a, string=self._branches[b][0] == "string")
            out[b] = a
        return out

    def array(self, name, entry_start=None, entry_stop=None, threads=0, library="ak"):
        return self.arrays([name], entry_start, entry_stop, threads, library)[name]


# ---------------------------------------------------------------- writing
_ALGORITHMS = {"zlib": "zlib", "lzma": "lzma", "xz": "lzma", "lz4": "lz4", "zstd": "zstd", "none": "none"}
_DEFAULT_LEVEL = {"zlib": 1, "lzma": 9, "lz4": 4, "zstd": 5, "none": 0}
_CODES = {1: "zlib", 2: "lzma", 4: "lz4", 5: "zstd"}


def compression(spec):
    """(algorithm, level) of "zstd", "zstd:5", ("zlib", 1), ROOT's 100 * algorithm + level (505), None (zlib 1, as
    uproot), or an uproot compression object (uproot.ZSTD(5), read by name: uproot is not needed)."""
    if spec is None:
        return "zlib", 1
    if isinstance(spec, (int, np.integer)):
        spec = int(spec)
        if spec == 0:
            return "none", 0
        if spec // 100 not in _CODES:
            raise ValueError(f"compression {spec}: 100 * algorithm (1 zlib, 2 lzma, 4 lz4, 5 zstd) + level")
        return _CODES[spec // 100], spec % 100
    if isinstance(spec, str):
        name, _, level = spec.partition(":")
        algo = _ALGORITHMS.get(name.strip().lower())
        if algo is None:
            raise ValueError(f"compression {spec!r}: zlib, lzma, lz4, zstd or none (as 'zstd:5')")
        return algo, int(level) if level else _DEFAULT_LEVEL[algo]
    if isinstance(spec, tuple) and len(spec) == 2:
        algo = _ALGORITHMS.get(str(spec[0]).lower())
        if algo is None:
            raise ValueError(f"compression {spec!r}: zlib, lzma, lz4, zstd or none")
        return algo, int(spec[1])
    name = type(spec).__name__.lower()
    if name in _ALGORITHMS and hasattr(spec, "level"):  # uproot.ZLIB(1), uproot.ZSTD(5), ...
        return _ALGORITHMS[name], int(spec.level)
    raise TypeError(f"compression {spec!r}: a name ('zstd:5'), (name, level), a ROOT code (505) or None")


def _uproot_field_name(outer, inner):
    return inner if outer == "" else f"{outer}_{inner}"


def _counter_name(name):
    return f"n{name}"


_WRITABLE = {np.dtype(t) for t in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
                                   "float32", "float64")}


def _number_dtype(d, name):
    d = np.dtype(d)
    if d.byteorder == ">" or (d.byteorder == "=" and not np.little_endian):
        d = d.newbyteorder("=")
    if d not in _WRITABLE:
        raise TypeError(f"branch {name}: {d} cannot be written to a TTree (bool, (u)int8-64, float32/64)")
    return d


def _as_lists(layout, name):
    """a ListOffsetArray of the list layout (RegularArray, ListArray: converted)."""
    layout = L.strip(layout)
    if isinstance(layout, ak.contents.RegularArray):
        layout = layout.to_ListOffsetArray64(False)
    if isinstance(layout, ak.contents.ListArray):
        layout = layout.to_ListOffsetArray64(True)
    if not isinstance(layout, ak.contents.ListOffsetArray):
        raise TypeError(f"branch {name}: {layout.form.type} cannot be written to a TTree")
    return layout


def _numbers(content, name):
    content = L.strip(content)
    if not isinstance(content, ak.contents.NumpyArray) or content.data.ndim != 1:
        raise TypeError(f"branch {name}: lists of {content.form.type} cannot be written (lists of numbers only)")
    return np.asarray(content.data)


def _list_parts(layout, name):
    """(offsets int64 n + 1, content numpy) of a list of numbers or a string array."""
    layout = _as_lists(layout, name)
    return np.asarray(layout.offsets, dtype=np.int64), _numbers(layout.content, name)


def _list_of_records(layout):
    """a collection as ak.zip makes it: lists whose items are records."""
    layout = L.strip(layout)
    if not isinstance(layout, (ak.contents.ListOffsetArray, ak.contents.ListArray, ak.contents.RegularArray)):
        return False
    return isinstance(L.strip(layout.content), ak.contents.RecordArray) and not L.is_string(layout)


def _field_parts(layout, field, name):
    """(offsets, content) of field `field` of a collection: a list of records, or a record of lists."""
    layout = L.strip(layout)
    if isinstance(layout, ak.contents.RecordArray):
        return _list_parts(layout.content(field), name)
    lists = _as_lists(layout, name)
    return np.asarray(lists.offsets, dtype=np.int64), _numbers(L.strip(lists.content).content(field), name)


def _flat_numpy(v, name):
    """a numpy array of one number (or a fixed-size array) per entry, or None when v is not one."""
    if isinstance(v, np.ndarray):
        return v
    layout = L.strip(ak.to_layout(v))
    if isinstance(layout, ak.contents.NumpyArray):
        return np.asarray(layout.data)
    if isinstance(layout, ak.contents.RegularArray) and isinstance(L.strip(layout.content), ak.contents.NumpyArray) \
            and not L.is_string(layout):
        return np.asarray(ak.to_numpy(ak.Array(layout)))
    if isinstance(layout, (ak.contents.ByteMaskedArray, ak.contents.BitMaskedArray, ak.contents.IndexedOptionArray,
                           ak.contents.UnmaskedArray)):
        raise TypeError(f"branch {name}: missing values (option type {layout.form.type}) cannot be written to a TTree")
    return None


class TreeWriter:
    """a TTree written cluster by cluster: the first extend() fixes the branches (from the arrays' types, as uproot's
    mktree), each extend() is one cluster (one basket per branch), close() writes the TTree metadata (also on leaving a
    `with` block without an error). A new file at `path`, or (writer=) a tree of an open Writer, `tree` its path there
    ("dir/Events"). compression: see `compression`; threads: compression threads (0 / 1: this one)."""

    def __init__(self, path=None, tree="Events", compression=None, title="", threads=0, field_name=_uproot_field_name,
                 counter_name=_counter_name, writer=None):
        if (path is None) == (writer is None):
            raise TypeError("TreeWriter: a path (a new file) or writer= (a tree in an open file)")
        self._own = writer is None
        self.writer = Writer(path, compression) if writer is None else writer
        self.path, self.tree, self.title = self.writer.path, tree, title
        self.threads = int(threads or 0)
        self.field_name, self.counter_name = field_name, counter_name
        self._w = None
        self._plan = None  # [(branch, source key, field or None, kind, dtype, inner)]

    # ------------------------------------------------------------ the branches of the first extend
    def _make_plan(self, data):
        plan = []

        def add(name, *rest):
            # a counter replaces a branch of the same name (nJet given with the collection Jet), as uproot's mktree
            for i, p in enumerate(plan):
                if p[0] == name:
                    if rest[2] == "counter" and p[3] != "counter":
                        del plan[i]
                        break
                    if rest[2] != "counter" and p[3] == "counter":
                        return
                    raise ValueError(f"branch {name} would be written twice")
            plan.append((name,) + rest)

        for key, v in data.items():
            flat = _flat_numpy(v, key)
            if flat is not None:
                if flat.ndim not in (1, 2):
                    raise TypeError(f"branch {key}: arrays of {flat.ndim} dimensions cannot be written (1 or 2)")
                add(key, key, None, "flat", _number_dtype(flat.dtype, key), 1 if flat.ndim == 1 else flat.shape[1])
                continue
            layout = L.strip(ak.to_layout(v))
            if L.is_string(layout):
                add(key, key, None, "string", np.dtype(np.uint8), 1)
                continue
            if _list_of_records(layout):
                record = L.strip(_as_lists(layout, key).content)
                if record.is_tuple:
                    raise TypeError(f"branch {key}: tuples cannot be written (records with field names only)")
                counter = self.counter_name(key)
                add(counter, key, None, "counter", np.dtype(np.int32), 1)
                for f in record.fields:
                    content = _numbers(record.content(f), self.field_name(key, f))
                    add(self.field_name(key, f), key, f, "jagged", _number_dtype(content.dtype, f), counter)
                continue
            if isinstance(layout, ak.contents.RecordArray):
                if layout.is_tuple:
                    raise TypeError(f"branch {key}: tuples cannot be written (records with field names only)")
                kinds = {}
                for f in layout.fields:
                    sub = L.strip(layout.content(f))
                    fname = self.field_name(key, f)
                    if L.is_string(sub):
                        raise TypeError(f"branch {fname}: strings inside a record cannot be written")
                    flat_f = _flat_numpy(ak.Array(sub), fname)
                    kinds[f] = "flat" if flat_f is not None else "list"
                if "list" in kinds.values():
                    if "flat" in kinds.values():
                        raise TypeError(f"branch {key}: a record of lists and of single values cannot be written "
                                        f"(fields {sorted(f for f, k in kinds.items() if k == 'flat')} are single)")
                    counter = self.counter_name(key)
                    add(counter, key, None, "counter", np.dtype(np.int32), 1)
                    for f in layout.fields:
                        _, content = _list_parts(layout.content(f), self.field_name(key, f))
                        add(self.field_name(key, f), key, f, "jagged", _number_dtype(content.dtype, f), counter)
                else:
                    for f in layout.fields:
                        flat_f = _flat_numpy(ak.Array(layout.content(f)), f)
                        add(self.field_name(key, f), key, f, "flat", _number_dtype(flat_f.dtype, f),
                            1 if flat_f.ndim == 1 else flat_f.shape[1])
                continue
            _, content = _list_parts(layout, key)
            counter = self.counter_name(key)
            add(counter, key, None, "counter", np.dtype(np.int32), 1)
            add(key, key, None, "jagged", _number_dtype(content.dtype, key), counter)
        order = plan  # each counter comes before its lists
        index = {p[0]: i for i, p in enumerate(order)}
        specs = []
        for name, _, _, kind, dtype, inner in order:
            counter = index[inner] if kind == "jagged" else -1
            specs.append((name, dtype.name, 1 if kind in ("jagged", "counter", "string") else int(inner), counter,
                          kind == "counter", kind == "string"))
        return order, specs

    def _columns(self, data, n):
        """one (array, offsets or None) per planned branch."""
        if n == 0:  # no entries: empty arrays of the planned types (an empty awkward array may have no type)
            return [(np.empty(0, dtype), np.zeros(1, np.int64) if kind in ("jagged", "string") else None)
                    for _, _, _, kind, dtype, _ in self._plan]
        out, counts = [], {}
        cache = {}

        def parts(key, field, name):
            k = (key, field)
            if k not in cache:
                layout = L.strip(ak.to_layout(data[key]))
                cache[k] = _list_parts(layout, name) if field is None else _field_parts(layout, field, name)
            return cache[k]

        for name, key, field, kind, dtype, inner in self._plan:
            if key not in data:
                raise KeyError(f"extend: no data for {key} (the first extend wrote it)")
            if kind == "flat":
                v = data[key] if field is None else ak.Array(L.strip(ak.to_layout(data[key])).content(field))
                a = _flat_numpy(v, name)
                if a is None:
                    raise TypeError(f"branch {name}: not one value per entry in this extend")
                a = np.ascontiguousarray(a, dtype=dtype)
                if len(a) != n or (a.ndim == 2 and a.shape[1] != inner) or (a.ndim == 1) != (inner == 1):
                    raise ValueError(f"branch {name}: shape {a.shape} for {n} entries of {inner}")
                out.append((a.reshape(-1), None))
            elif kind == "counter":
                out.append(None)  # filled from the first list below
            elif kind == "string":
                layout = L.strip(ak.to_layout(data[key]))
                offsets, content = _list_parts(layout, name)
                out.append((np.ascontiguousarray(content, dtype=np.uint8), np.ascontiguousarray(offsets)))
            else:
                offsets, content = parts(key, field, name)
                if len(offsets) != n + 1:
                    raise ValueError(f"branch {name}: {len(offsets) - 1} entries, {n} expected")
                c = np.diff(offsets).astype(np.int32)
                prev = counts.get(inner)
                if prev is None:
                    counts[inner] = c
                elif not np.array_equal(prev, c):
                    bad = int(np.flatnonzero(prev != c)[0])
                    raise ValueError(f"branch {name}: entry {bad} has {c[bad]} items, its counter {inner} has "
                                     f"{prev[bad]} (the fields of a record must have the same lists)")
                out.append((np.ascontiguousarray(content, dtype=dtype), np.ascontiguousarray(offsets)))
        for i, (name, key, field, kind, dtype, inner) in enumerate(self._plan):
            if kind == "counter":
                c = counts.get(name)
                if c is None:
                    raise ValueError(f"counter {name}: no list branch")
                out[i] = (c, None)
        return out

    def extend(self, data):
        """append one cluster: {name: numpy / awkward array}, every value with the same number of entries."""
        if not data:
            raise ValueError("extend: no branches")
        lengths = {k: len(v) for k, v in data.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"extend: branches of different lengths {lengths}")
        n = next(iter(lengths.values()))
        if self._plan is None:
            self._plan, specs = self._make_plan(data)
            self._w = self.writer._file().tree(self.tree, self.title, specs, self.threads)
        self._w.extend(n, self._columns(data, n))

    @property
    def entries(self):
        return 0 if self._w is None else self._w.entries

    def close(self):
        """the TTree written (and the file closed, when this writer made it)."""
        if self._w is not None:
            self._w.finish()
            self._w = None
        if self._own:
            self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type is None:
            self.close()
        else:  # an error: the file stays incomplete
            self._w = None
            if self._own:
                self.writer._abandon()


# ---------------------------------------------------------------- files with histograms, trees, directories
class Writer:
    """a new ROOT file (as uproot.recreate): w["dir/name"] = histogram writes a TH1D / TH2D / TH3D (THnD beyond three
    axes), w.put(...) the same with options, w.mktree("dir/Events") a TreeWriter, w.mkdir("dir") an empty directory;
    close() (or leaving the `with` block) finishes the trees and writes the directories. Directories in a path are made
    when first named; a name is written once per directory."""

    def __init__(self, path, compression=None):
        self.path = os.fspath(path)
        self.algorithm, self.level = globals()["compression"](compression)
        self._f = _root.FileWriter(self.path, self.algorithm, self.level)

    def _file(self):
        if self._f is None:
            raise ValueError(f"{self.path}: the file is closed")
        return self._f

    def put(self, path, hist, title=None, entries=None, thn=False):
        """the histogram `hist` at `path` ("dir/sub/name"): a hist / boost-histogram object, a Hist, or what
        np.histogram / histogram2d / histogramdd return. title: the histogram's (default: the hist's label / name, or
        ""); entries: fEntries (default: ROOT's own choice after ResetStats, see Hist); thn: a THnD whatever the
        number of axes."""
        h = as_hist(hist)
        title = h.title if title is None else str(title)
        entries = h.entries if entries is None else float(entries)
        thn = bool(thn) or len(h.axes) > 3
        values, sumw2 = h.storage(thn)
        self._file().put_hist(path, title, h.axis_specs(thn), values, sumw2, entries, thn)

    def __setitem__(self, path, hist):
        self.put(path, hist)

    def mkdir(self, path):
        self._file().mkdir(path)

    def mktree(self, path="Events", title="", threads=0, field_name=_uproot_field_name, counter_name=_counter_name):
        """a TreeWriter of a TTree at `path` in this file (finished at close() at the latest)."""
        return TreeWriter(tree=path, title=title, threads=threads, field_name=field_name, counter_name=counter_name,
                          writer=self)

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def _abandon(self):
        self._f = None  # the file stays incomplete

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type is None:
            self.close()
        else:
            self._abandon()


def recreate(path, compression=None):
    """a new ROOT file to write histograms and trees into (see Writer)."""
    return Writer(path, compression)


class Axis:
    """one histogram axis: regular (nbins, lo, hi), variable (edges), or labelled (one label per bin, as a category
    axis: bins [0, n) with the labels on them)."""

    def __init__(self, nbins=None, lo=None, hi=None, edges=None, labels=None, title="", name=""):
        self.title, self.name = str(title), str(name)
        self.bin_labels = None
        self.labels = None if labels is None else [str(x) for x in labels]
        self.edges = None if edges is None else np.asarray(edges, dtype=np.float64)
        if self.labels is not None:
            self.nbins, self.lo, self.hi = len(self.labels), 0.0, float(len(self.labels))
            if self.nbins == 0:
                raise ValueError("a labelled axis needs at least one label")
        elif self.edges is not None:
            if self.edges.ndim != 1 or len(self.edges) < 2 or not np.all(np.diff(self.edges) > 0):
                raise ValueError(f"bin edges must be at least two increasing values: {edges!r}")
            self.nbins, self.lo, self.hi = len(self.edges) - 1, float(self.edges[0]), float(self.edges[-1])
        else:
            if nbins is None or lo is None or hi is None or int(nbins) < 1 or not float(hi) > float(lo):
                raise ValueError(f"a regular axis needs nbins >= 1 and lo < hi: {nbins!r}, {lo!r}, {hi!r}")
            self.nbins, self.lo, self.hi = int(nbins), float(lo), float(hi)

    @classmethod
    def of(cls, spec):
        """an Axis of (nbins, lo, hi), an array of edges, a list of str labels, or an Axis."""
        if isinstance(spec, Axis):
            return spec
        if isinstance(spec, tuple) and len(spec) == 3 and not isinstance(spec[0], str):
            return cls(*spec)
        seq = list(spec)
        if seq and all(isinstance(x, str) for x in seq):
            return cls(labels=seq)
        return cls(edges=spec)

    def bin_edges(self):
        """the nbins + 1 edges (regular: ROOT's TAxis::GetBinLowEdge, xmin + i * width; labelled: 0 .. n)."""
        if self.edges is not None:
            return self.edges
        return self.lo + np.arange(self.nbins + 1) * ((self.hi - self.lo) / self.nbins)

    def spec(self, name):
        edges = [] if self.edges is None else self.edges.tolist()
        return (self.name or name, self.title, self.nbins, self.lo, self.hi, edges, self.labels or [])


class Hist:
    """a histogram: axes (Axis or what Axis.of takes), values and optionally variances (sum of squared weights:
    fSumw2; None: none, ROOT's errors are then sqrt(|content|)), both of shape (nbins, ...) without under- / overflow
    or (nbins + 2, ...) with them, axis 0 first (as numpy / hist); kept with the flow bins. entries: fEntries; None
    (writing): as ROOT 6.40's TH1::ResetStats sets it, over every cell (sum w)^2 / sum w^2 with variances, sum w
    without. Read from a file (File[name]): also name, cls (TH1D, TH2F, THnT<double>, ...) and stats (ROOT's stored
    fTsumw, fTsumw2, fTsumwx, fTsumwx2 per axis); to_hist() / to_numpy() convert it, and a Writer writes it back."""

    def __init__(self, axes, values, variances=None, entries=None, title="", name="", cls=None):
        self.axes = [Axis.of(a) for a in axes]
        self.title, self.entries = str(title), None if entries is None else float(entries)
        self.name, self.cls, self.stats = str(name), cls, None
        self.values = self._with_flow(values, "values")
        self.variances = None if variances is None else self._with_flow(variances, "variances")

    @classmethod
    def _read(cls, d):
        axes = []
        for name, title, nbins, lo, hi, edges, labels in d["axes"]:
            if labels and all(labels):
                ax = Axis(labels=labels, title=title, name=name)
                ax.lo, ax.hi = float(lo), float(hi)
            elif edges:
                ax = Axis(edges=edges, title=title, name=name)
            else:
                ax = Axis(nbins, lo, hi, title=title, name=name)
            ax.bin_labels = list(labels) if labels and not all(labels) else None  # labels on some bins only
            axes.append(ax)
        shape = tuple(a.nbins + 2 for a in axes)
        order = "C" if d["thn"] else "F"  # THn: the last axis fastest; TH: x fastest
        values = np.asarray(d["values"]).reshape(shape, order=order)
        w2 = None if d["sumw2"] is None else np.asarray(d["sumw2"]).reshape(shape, order=order)
        h = cls(axes, values, w2, entries=d["entries"], title=d["title"], name=d["name"], cls=d["class"])
        h.stats = {k: d[k] for k in ("tsumw", "tsumw2", "tsumwx", "tsumwx2")}
        return h

    @property
    def errors(self):
        """sqrt(variances), or sqrt(|values|) without fSumw2 (ROOT's GetBinError)."""
        return np.sqrt(self.variances if self.variances is not None else np.abs(self.values))

    def to_numpy(self, flow=False):
        """(values, edges per axis), as np.histogram / histogramdd return them (flow: with the under- / overflow,
        the edges then with -inf / +inf at the ends)."""
        v = self.values if flow else self.values[tuple(slice(1, -1) for _ in self.axes)]
        edges = [a.bin_edges() for a in self.axes]
        if flow:
            edges = [np.concatenate([[-np.inf], e, [np.inf]]) for e in edges]
        return (v, *edges)

    def to_hist(self):
        """a hist.Hist: Regular / Variable axes (with under- and overflow), StrCategory for labelled ones (an overflow
        bin; their underflow must be empty), Weight storage with fSumw2, Double without."""
        import hist as _hist
        axes, keep = [], []
        for a in self.axes:
            name = a.name or ""
            if a.labels is not None:
                axes.append(_hist.axis.StrCategory(a.labels, name=name, label=a.title, overflow=True))
                keep.append(slice(1, None))
            elif a.edges is not None:
                axes.append(_hist.axis.Variable(a.edges, name=name, label=a.title))
                keep.append(slice(None))
            else:
                axes.append(_hist.axis.Regular(a.nbins, a.lo, a.hi, name=name, label=a.title))
                keep.append(slice(None))
        names = [ax.name for ax in axes]
        if len(set(n for n in names if n)) < len([n for n in names if n]):
            for ax, i in zip(axes, range(len(axes))):
                ax.name = f"axis{i}"
        for i, a in enumerate(self.axes):
            if a.labels is not None and np.any(np.take(self.values, 0, axis=i) != 0):
                raise ValueError(f"{self.name}: the labelled axis {i} has an underflow content, which a category axis "
                                 f"cannot hold")
        storage = _hist.storage.Weight() if self.variances is not None else _hist.storage.Double()
        h = _hist.Hist(*axes, storage=storage, name=self.name or None, label=self.title or None)
        sel = tuple(keep)
        view = h.view(flow=True)
        if self.variances is not None:
            view.value[...] = self.values[sel]
            view.variance[...] = self.variances[sel]
        else:
            view[...] = self.values[sel]
        return h

    def _with_flow(self, a, what):
        a = np.asarray(a, dtype=np.float64)
        n = tuple(ax.nbins for ax in self.axes)
        if a.shape == tuple(k + 2 for k in n):
            return a
        if a.shape == n:
            return np.pad(a, 1)
        raise ValueError(f"{what}: shape {a.shape} for axes of {n} bins (with or without the two flow bins)")

    def axis_specs(self, thn):
        names = [f"axis{i}" for i in range(len(self.axes))] if thn else ["xaxis", "yaxis", "zaxis"]
        return [ax.spec(name) for ax, name in zip(self.axes, names)]

    def storage(self, thn):
        """(values, sumw2 or None) flattened in the class's order: TH x fastest (Fortran), THn the last axis fastest."""
        order = "C" if thn else "F"
        v = np.ascontiguousarray(self.values.ravel(order=order))
        w2 = None if self.variances is None else np.ascontiguousarray(self.variances.ravel(order=order))
        return v, w2


def _hist_axis(ax):
    """(Axis, has underflow, has overflow) of a boost-histogram / hist axis."""
    kind = type(ax).__name__
    title = str(getattr(ax, "label", "") or "")  # hist: the label, else the name (TAxis keeps xaxis / yaxis / ...)
    traits = ax.traits
    if kind in ("IntCategory", "StrCategory"):
        labels = [str(ax.value(i)) for i in range(len(ax))]
        return Axis(labels=labels, title=title), False, bool(traits.overflow)
    edges = np.asarray(ax.edges, dtype=np.float64)
    n = len(edges) - 1
    if kind in ("Integer", "Boolean") or (kind == "Regular" and getattr(ax, "transform", None) is None):
        out = Axis(n, edges[0], edges[-1], title=title)
    else:  # Variable, a transformed Regular (log, sqrt, pow)
        out = Axis(edges=edges, title=title)
    return out, bool(traits.underflow), bool(traits.overflow)


def as_hist(obj):
    """a Hist of a Hist, a hist / boost-histogram object, or np.histogram / histogram2d / histogramdd output."""
    if isinstance(obj, Hist):
        return obj
    if hasattr(obj, "axes") and hasattr(obj, "view") and hasattr(obj, "storage_type"):
        storage = obj.storage_type.__name__
        if storage in ("Mean", "WeightedMean"):
            raise TypeError(f"a {storage} storage (a profile) cannot be written as a TH1 / TH2 / TH3 / THnD")
        axes, flows = [], []
        for ax in obj.axes:
            a, under, over = _hist_axis(ax)
            axes.append(a)
            flows.append((under, over))

        def full(a):  # with both flow bins on every axis (zeros where the axis has none)
            a = np.asarray(a, dtype=np.float64)
            return np.pad(a, [(0 if u else 1, 0 if o else 1) for u, o in flows])

        values = full(obj.values(flow=True))
        variances = full(obj.variances(flow=True)) if storage == "Weight" else None
        title = str(getattr(obj, "label", None) or getattr(obj, "name", None) or "")
        h = Hist(axes, values, variances, title=title)
        return h
    if isinstance(obj, tuple) and len(obj) >= 2:  # np.histogram: (values, edges); 2d: (H, xe, ye); dd: (H, [edges])
        values = obj[0]
        edges = list(obj[1]) if len(obj) == 2 and np.ndim(values) > 1 else list(obj[1:])
        return Hist([Axis(edges=e) for e in edges], values)
    raise TypeError(f"cannot write {type(obj).__name__} as a histogram: a hist / boost-histogram object, "
                    f"akstream.root.Hist, or np.histogram output")


def write(path, data, tree="Events", compression=None, title="", threads=0, field_name=_uproot_field_name):
    """one TTree of `data` ({name: array}) in a new file at `path`, in clusters of about 32 MB."""
    with TreeWriter(path, tree, compression, title, threads, field_name) as w:
        n = len(next(iter(data.values())))
        nbytes = sum(_nbytes(v) for v in data.values())
        step = max(1000, int(n * min(1.0, (32 << 20) / max(nbytes, 1)))) if n else 1
        for s in range(0, max(n, 1), step):
            w.extend({k: v[s:s + step] for k, v in data.items()})
    return path


def _nbytes(v):
    return v.nbytes if isinstance(v, np.ndarray) else ak.Array(v).nbytes


__all__ = ["Axis", "Directory", "File", "Hist", "Tree", "TreeWriter", "Writer", "as_hist", "compression", "open", "recreate", "write"]
