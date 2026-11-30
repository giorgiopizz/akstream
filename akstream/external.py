"""External element-wise functions as columns, nodes akstream knows (row-local, recomputed on the rows a variation
changes, listed by aks.explain and counted in last_stats["opaque"]), instead of aks.apply:

    aks.elementwise(fn)       fn(*flat numpy arrays) -> flat array(s): a C / C++ / numpy kernel, out[i] from the
                              inputs' element i only (a ufunc-like contract, so it can never break row-locality)
    aks.correction(path, key) a correctionlib correction

    cb = aks.elementwise(_scare.cb_invcdf)
    df["u"] = cb(df.mu1_cb_mean, df.mu1_cb_sigma, df.mu1_cb_alpha, df.mu1_cb_n, df.mu1_rnd)
    jec = aks.correction("jet_jerc.json.gz", "Summer24_V1_MC_L1L2L3Res_AK4PFPuppi", compound=True)
    df["sf"] = jec(df.Jet.area, df.Jet.eta, df.Jet.pt_raw, df.Rho_fixedGridRhoFastjetAll, df.Jet.phi)

Inputs are columns (one value per row, or one-level jagged ones: evaluated per object, with the per-row columns
repeated for each object), numbers, or strings. A correction converts its inputs to the declared types (real ->
float64, int -> int64), as correctionlib's C++ evaluate converts them, so the results are the same bits as a C++
(RDataFrame) call. aks.correction needs correctionlib (not a dependency of akstream).
"""
import os

import awkward as ak
import numpy as np

from . import jagged


def elementwise(fn=None, *, name=None):
    """fn as an element-wise column function (also as a decorator: @aks.elementwise)."""
    if fn is None:
        return lambda f: Elementwise(f, name)
    return Elementwise(fn, name)


def _flat(name, values, convert=None):
    """(offsets of the jagged inputs or None, the flat arguments): jagged inputs flattened (the same counts), per-row
    ones repeated per object, numbers and strings as they are; convert(k, array or number) -> the k-th argument."""
    offsets = None
    for v in values:
        if isinstance(v, ak.Array):
            s = jagged.simple(v)
            if s is None:
                raise TypeError(f"{name}: an input of type {v.type} (jagged inputs: lists of numbers)")
            if offsets is None:
                offsets = s[0]
            elif not np.array_equal(offsets, s[0]):
                raise ValueError(f"{name}: jagged inputs with different numbers of objects per row")
    counts = None if offsets is None else np.diff(offsets)
    args = []
    for k, v in enumerate(values):
        if isinstance(v, (str, bytes)):
            args.append(v)
            continue
        if isinstance(v, ak.Array):
            a = jagged.simple(v)[1]
        elif np.isscalar(v):
            a = v
        else:
            a = np.asarray(v)
            if counts is not None:
                a = np.repeat(a, counts)
        args.append(a if convert is None else convert(k, a))
    return offsets, args


def _unflat(offsets, out):
    if isinstance(out, dict):
        return {k: _unflat(offsets, v) for k, v in out.items()}
    out = np.asarray(out)
    return out if offsets is None else jagged.wrap(offsets, out)


class Elementwise:
    """an element-wise function of flat arrays as a column function: lazy on columns, evaluated on arrays. The
    function returns an array (or a dict of arrays) with one element per input element."""
    _akstream_opaque = "kernel"

    def __init__(self, fn, name=None, opaque="kernel"):
        self.fn = fn
        self.__name__ = name or getattr(fn, "__name__", "elementwise")
        self.opaque = opaque  # None for akstream's own kernels (hep.libm): not listed as opaque by aks.explain

    def __repr__(self):
        return f"aks.elementwise({self.__name__})"

    def __call__(self, *args):
        from . import _lazy
        from .expr import call
        if _lazy(*args):
            out = call(self, *args, _name=self.__name__)
            out.node.opaque = self.opaque
            return out
        offsets, flat = _flat(self.__name__, args)
        return _unflat(offsets, self.fn(*flat))


def correction(path, key, compound=False):
    """the correction `key` of a correctionlib json (compound: a compound correction); call it on columns."""
    return Correction(path, key, compound)


class Correction:
    """a correctionlib correction, loaded once per process; pickles as (path, key, compound) to travel to workers.
    One object per (file, key, compound) in a process, so that the same call on the same columns is one node of the
    graph (computed once)."""
    _akstream_opaque = "correction"
    _instances = {}
    _loaded = {}

    def __new__(cls, path, key, compound=False):
        k = (os.path.abspath(path), key, bool(compound))
        obj = cls._instances.get(k)
        if obj is None:
            obj = cls._instances[k] = super().__new__(cls)
            obj.path, obj.key, obj.compound = k
            obj.__name__ = f"correction:{key}"
        return obj

    def __reduce__(self):
        return Correction, (self.path, self.key, self.compound)

    def __repr__(self):
        return f"aks.correction({self.path!r}, {self.key!r}" + (", compound=True)" if self.compound else ")")

    def get(self):
        """the correctionlib object (loaded in this process on first use)."""
        k = (os.getpid(), self.path, self.key, self.compound)
        c = Correction._loaded.get(k)
        if c is None:
            try:
                import correctionlib
            except ImportError as err:
                raise ImportError("aks.correction needs correctionlib (pip install correctionlib)") from err
            cset = Correction._loaded.get((os.getpid(), self.path))
            if cset is None:
                cset = Correction._loaded[(os.getpid(), self.path)] = correctionlib.CorrectionSet.from_file(self.path)
            c = Correction._loaded[k] = (cset.compound if self.compound else cset)[self.key]
        return c

    @property
    def inputs(self):
        """[(name, type)] of the correction's inputs."""
        return [(i.name, i.type) for i in self.get().inputs]

    def __call__(self, *args):
        from . import _lazy
        from .expr import call
        if _lazy(*args):
            n = len(self.get().inputs)
            if len(args) != n:
                raise TypeError(f"{self.__name__}: {len(args)} inputs given, the correction takes {n}: "
                                f"{[name for name, _ in self.inputs]}")
            out = call(self, *args, _name=self.__name__)
            out.node.opaque = "correction"
            return out
        return self.evaluate(*args)

    def evaluate(self, *values):
        """on arrays: per-row numpy arrays, one-level jagged awkward arrays (evaluated per object, the per-row values
        repeated for each object), numbers and strings."""
        c = self.get()
        types = [i.type for i in c.inputs]

        def convert(k, a):
            if types[k] == "real":
                return float(a) if np.isscalar(a) else np.asarray(a, np.float64)
            if types[k] == "int":
                return int(a) if np.isscalar(a) else np.asarray(a).astype(np.int64)
            return a
        offsets, args = _flat(self.__name__, values, convert)
        return _unflat(offsets, np.asarray(c.evaluate(*args), np.float64))
