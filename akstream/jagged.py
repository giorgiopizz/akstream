"""Fast paths for the most common awkward layout: one level of lists of plain numbers ("var * float32").

awkward handles any layout through its broadcasting machinery, at a fixed cost and with intermediate arrays per
operation; for this layout an elementwise operation is just the same numpy operation on the flat contents, and row
operations are one gather. Every function returns None (or falls back to awkward) when the layout is anything else,
so the results are always those of awkward (values, dtypes, and the "var * T" type).

    simple(x)                  -> (offsets starting at 0, flat numpy contents) or None
    wrap(offsets, contents)    -> a ListOffsetArray
    elementwise(fn, args, kw)  -> fn on the flat contents (jagged args with equal counts, per-row numpy, scalars) or None
    mask(x, m)                 -> x[m] for a jagged boolean m with the same counts, or None
    index(x, i)                -> x[i] for a jagged integer index i (per-row positions), or None
    take(x, index)             -> rows of x, contiguous, or None
    combine(a, b, from_b)      -> rows from a / b interleaved, or None
    concat(pieces)             -> rows of every piece one after the other, or None
    repeat(values, counts)     -> np.repeat(values, counts)

The gathers run in akstream._core.hep (one pass, elements copied by size: the same bits as the numpy gathers below, which
remain for what it does not handle: element sizes other than 1 / 2 / 4 / 8 bytes, object arrays).
"""
import operator
import weakref

import awkward as ak
import numpy as np

from ._core import hep as _hep
from . import layouts as L

_SIZES = (1, 2, 4, 8)


def simple(x):
    if not isinstance(x, ak.Array):
        return None
    layout = x.layout
    parts = L.list_parts(layout)
    data = None if parts is None else L.numbers(parts[2])
    if data is None:
        return None
    if isinstance(layout, ak.contents.ListOffsetArray):
        offsets = np.asarray(layout.offsets, dtype=np.int64)
        if offsets[0] != 0 or offsets[-1] != len(data):
            data = data[offsets[0]:offsets[-1]]
            offsets = offsets - offsets[0]
        return offsets, data
    starts, stops = parts[0], parts[1]
    counts = stops - starts
    offsets = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    if len(starts) and np.array_equal(starts[1:], stops[:-1]):  # contiguous view
        return offsets, data[starts[0]:stops[-1]]
    if _native(data):
        return _hep.gather_rows(data, starts, counts)
    return offsets, data[_gather_index(starts, counts, offsets)]


def _native(*arrays):
    return all(a.ndim == 1 and a.dtype.itemsize in _SIZES and not a.dtype.hasobject
                                    for a in arrays)


def repeat(values, counts):
    """np.repeat(values, counts) (one value per row repeated over the row's objects)."""
    values, counts = np.asarray(values), np.asarray(counts)
    if counts.ndim == 1 and counts.dtype.kind in "iu" and _native(values):
        return _hep.repeat(values, counts)
    return np.repeat(values, counts)


def _gather_index(starts, counts, offsets):
    """flat source index of every element of rows (starts, counts) written at offsets."""
    total = int(offsets[-1])
    return np.repeat(starts - offsets[:-1], counts) + np.arange(total, dtype=np.int64)


def wrap(offsets, data):
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), ak.contents.NumpyArray(data)))


# ---------------------------------------------------------------- elementwise
ELEMENTWISE = {operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod, operator.pow,
               operator.and_, operator.or_, operator.xor, operator.lt, operator.le, operator.gt, operator.ge,
               operator.eq, operator.ne, operator.neg, operator.invert, np.abs, np.where}


def elementwise(fn, args, kwargs):
    """fn(*args) computed on the flat contents, or None when not applicable."""
    if kwargs or not (fn in ELEMENTWISE or isinstance(fn, np.ufunc)):
        return None
    offsets, counts, n = None, None, None
    flat = []
    for a in args:
        if isinstance(a, ak.Array):
            s = simple(a)
            if s is None:
                return None
            o, d = s
            if offsets is None:
                offsets, counts, n = o, np.diff(o), len(o) - 1
            elif len(o) != len(offsets) or not (o is offsets or np.array_equal(o, offsets)):
                return None
            flat.append(d)
        else:
            flat.append(a)
    if offsets is None:
        return None
    for i, a in enumerate(flat):  # one value per row: repeated over the row's objects (awkward broadcasting)
        if isinstance(a, np.ndarray) and a.ndim == 1 and not isinstance(args[i], ak.Array):
            if len(a) != n:
                return None
            flat[i] = repeat(a, counts)
        elif isinstance(a, np.ndarray) and a.ndim != 1 and a.ndim != 0:
            return None
    if fn is np.where:  # ak.where promotes Python scalars as 64-bit values (not NumPy 2's weak scalars)
        flat = [np.asarray(a) if np.isscalar(a) else a for a in flat]
    out = fn(*flat)
    if not isinstance(out, np.ndarray) or out.ndim != 1 or len(out) != offsets[-1]:
        return None
    return wrap(offsets, out)


def mask(x, m):
    """x[m] for a jagged boolean m with the same counts as x, or None."""
    sx, sm = simple(x), simple(m)
    if sx is None or sm is None or sm[1].dtype != np.bool_:
        return None
    (ox, dx), (om, dm) = sx, sm
    if len(ox) != len(om) or not np.array_equal(ox, om):
        return None
    if _native(dx):
        return wrap(*_hep.mask_rows(ox, dx, dm))
    kept = np.zeros(len(dm) + 1, np.int64)  # number of selected objects before each object
    np.cumsum(dm, out=kept[1:])
    return wrap(kept[ox], dx[dm])


# an index applied to several fields (jets[ak.argsort(jets.pt)]: pt, eta, phi, mass, ...): the per-row walk once, then
# plain gathers. Keyed by the index's contents array (held weakly: an entry goes with it), valid for fields with the
# same offsets. The first use runs index_rows as before; the second computes the flat positions, kept for the next ones.
_FLAT = {}


def _shared_flat(ox, oi, pos, key):
    k = id(key)
    e = _FLAT.get(k)
    if e is None or e[0]() is not key:
        try:
            ref = weakref.ref(key, lambda _, k=k: _FLAT.pop(k, None))
        except TypeError:
            return None
        _FLAT[k] = [ref, oi, ox, None]
        return None
    if (e[1] is not oi and not np.array_equal(e[1], oi)) or (e[2] is not ox and not np.array_equal(e[2], ox)):
        return None
    if e[3] is None:
        e[3] = _hep.index_flat(ox, oi, pos)
    return e[3]


def index(x, i):
    """x[i] for a jagged integer index i (positions inside each row, negative from the end; any number per row), as a
    contiguous array, or None. IndexError where a position is out of its row, as awkward."""
    sx, si = simple(x), simple(i)
    if sx is None or si is None or si[1].dtype.kind not in "iu":
        return None
    (ox, dx), (oi, di) = sx, si
    if len(ox) != len(oi):
        return None
    if _native(dx):
        pos = di.astype(np.int64, copy=False)
        flat = _shared_flat(ox, oi, pos, di)
        if flat is not None:  # the same index on another field of the collection: a plain gather
            return wrap(oi, dx[flat])
        return wrap(oi, _hep.index_rows(ox, dx, oi, pos))
    ci = np.diff(oi)
    n = np.repeat(np.diff(ox), ci)
    pos = di.astype(np.int64)
    pos = np.where(pos < 0, pos + n, pos)
    if len(pos) and (pos.min() < 0 or np.any(pos >= n)):
        raise IndexError("jagged index out of range of its row")
    return wrap(oi, dx[pos + np.repeat(ox[:-1], ci)])


def pick(x, i):
    """x[i] for i = ak.argmax(y, axis=1, keepdims=True) (one optional position per row): one object per row, None
    for an empty row, as awkward's layout (lists of an IndexedOptionArray); or None."""
    sx = simple(x)
    if sx is None or not isinstance(i, ak.Array):
        return None
    li = i.layout
    if not (isinstance(li, ak.contents.RegularArray) and li.size == 1
            and isinstance(li.content, ak.contents.ByteMaskedArray) and L.plain(li.content.content)
            and li.content.content.data.dtype.kind in "iu" and li.content.parameters == {} and li.parameters == {}):
        return None
    ox, dx = sx
    rows = len(ox) - 1
    if len(li) != rows:
        return None
    opt = li.content
    valid = (np.asarray(opt.mask)[:rows] != 0) == opt.valid_when
    pos = np.asarray(opt.content.data[:rows], dtype=np.int64)
    counts = np.diff(ox)
    pos = np.where(pos < 0, pos + counts, pos)
    if np.any(valid & ((pos < 0) | (pos >= counts))):
        return None  # awkward raises its IndexError
    index = np.where(valid, ox[:-1] + pos, -1)
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(np.arange(rows + 1, dtype=np.int64)),
                                                ak.contents.IndexedOptionArray(ak.index.Index64(index),
                                                                               ak.contents.NumpyArray(dx))))


# ---------------------------------------------------------------- awkward functions
# ak.<function>(...) on one level of lists of numbers, as awkward computes it: the same values in the same layout
# (tests/test_jagged_functions.py compares forms and values with awkward's). Each returns None for any other layout or
# argument, and awkward runs.
def _list_axis(axis):
    return isinstance(axis, int) and not isinstance(axis, bool) and axis in (1, -1)


def _option_numbers(layout):
    """the option layouts of one level of numbers that fill_none handles."""
    if isinstance(layout, (ak.contents.IndexedOptionArray, ak.contents.ByteMaskedArray, ak.contents.UnmaskedArray)):
        return L.plain(layout.content) and layout.parameters == {}
    return False


def flatten(array, axis=1, **kwargs):
    s = simple(array)
    if kwargs or s is None or axis != 1:
        return None
    return ak.Array(ak.contents.NumpyArray(s[1]))


def local_index(array, axis=-1, **kwargs):
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis):
        return None
    return wrap(s[0], _hep.local_index(s[0]))


def firsts(array, axis=1, **kwargs):
    if kwargs or not _list_axis(axis) or not isinstance(array, ak.Array):
        return None
    s = simple(array)
    if s is not None:
        return ak.Array(ak.contents.IndexedOptionArray(ak.index.Index64(_hep.firsts_index(s[0])),
                                                       ak.contents.NumpyArray(s[1])))
    layout = array.layout  # lists of options: x[ak.argmax(y, axis=1, keepdims=True)]
    if (isinstance(layout, ak.contents.ListOffsetArray) and isinstance(layout.content, ak.contents.IndexedOptionArray)
            and L.plain(layout.content.content) and layout.content.parameters == {}):
        first = _hep.firsts_index(np.asarray(layout.offsets, dtype=np.int64))
        inner = np.asarray(layout.content.index, dtype=np.int64)
        index = np.where(first >= 0, inner[np.maximum(first, 0)] if len(inner) else -1, -1)
        return ak.Array(ak.contents.IndexedOptionArray(ak.index.Index64(index), layout.content.content))
    return None


_ARG_DTYPES = {np.dtype(t) for t in ("f4", "f8", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8")}


def _arg_extreme(kernel, array, axis, keepdims, mask_identity, kwargs):
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis) or mask_identity is not True or keepdims not in (True, False) \
            or s[1].dtype not in _ARG_DTYPES:
        return None
    offsets, data = s
    pos = kernel(offsets, data)
    out = ak.contents.ByteMaskedArray(ak.index.Index8((pos < 0).view(np.int8)), ak.contents.NumpyArray(pos),
                                      valid_when=False)
    if keepdims:
        out = ak.contents.RegularArray(out, 1, zeros_length=len(pos))
    return ak.Array(out)


def argmax(array, axis=None, keepdims=False, mask_identity=True, **kwargs):
    return _arg_extreme(_hep.argmax_rows, array, axis, keepdims, mask_identity, kwargs)


def argmin(array, axis=None, keepdims=False, mask_identity=True, **kwargs):
    return _arg_extreme(_hep.argmin_rows, array, axis, keepdims, mask_identity, kwargs)


def argcombinations(array, n, replacement=False, axis=1, fields=None, parameters=None, with_name=None, **kwargs):
    s = simple(array)
    if kwargs or s is None or n != 2 or replacement is not False or axis != 1 or fields is not None \
            or parameters is not None or with_name is not None:
        return None
    offsets, first, second = _hep.combinations2(s[0])
    pairs = ak.contents.RecordArray([ak.contents.NumpyArray(first), ak.contents.NumpyArray(second)], None,
                                    length=len(first))
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), pairs))


def unflatten(array, counts, axis=0, **kwargs):
    """values (one number per object) back into rows of `counts` objects."""
    if kwargs or axis != 0:
        return None
    values = _numbers(array)
    counts = _numbers(counts)
    if values is None or counts is None or counts.dtype.kind not in "iu":
        return None
    offsets = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    if len(counts) and (counts.min() < 0 or offsets[-1] != len(values)):
        return None  # awkward raises
    return wrap(offsets, values)


def _numbers(x):
    """a 1-d numpy array of numbers (numpy, or a flat awkward array of numbers), else None."""
    if isinstance(x, ak.Array):
        x = x.layout
        if not (L.plain(x) and x.parameters == {}):
            return None
        x = np.asarray(x.data)
    if isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind in "biuf":
        return x
    return None


_FILL_DTYPES = {}


def fill_none(array, value, axis=-1, **kwargs):
    """ak.fill_none(x, scalar) for one level of optional numbers (ak.firsts, ak.argmax without keepdims): numbers of
    the dtype awkward gives (it promotes like numpy with the value as a 0-d array: ?float32 and 0.0 -> float64)."""
    if kwargs or axis != -1 or not isinstance(array, ak.Array) or not _option_numbers(array.layout):
        return None
    if not (isinstance(value, (bool, int, float)) or (isinstance(value, np.generic) and value.dtype.kind in "biuf")):
        return None
    layout = array.layout
    data = np.asarray(layout.content.data)
    key = (type(layout), data.dtype, type(value), np.asarray(value).dtype)
    dtype = _FILL_DTYPES.get(key)
    if dtype is None:
        dtype = _FILL_DTYPES[key] = _fill_dtype(type(layout), data.dtype, value)
    if dtype is False:
        return None
    n = len(layout)
    fill = np.asarray(value).astype(dtype)
    if isinstance(layout, ak.contents.IndexedOptionArray):
        index = np.asarray(layout.index, dtype=np.int64)
        kernel = getattr(_hep, f"fill_index_{_code(data.dtype)}_{_code(dtype)}", None)
        if kernel is not None:  # one pass, the same C conversion as astype
            return ak.Array(ak.contents.NumpyArray(kernel(index, data, fill.item())))
        missing = index < 0
        out = data.take(np.where(missing, 0, index)) if len(data) else np.zeros(n, data.dtype)
    elif isinstance(layout, ak.contents.ByteMaskedArray):
        missing = (np.asarray(layout.mask)[:n] != 0) != layout.valid_when
        out = data[:n]
    else:  # UnmaskedArray
        missing, out = None, data[:n]
    out = out.astype(dtype)  # a copy, in awkward's (numpy's) conversion
    if missing is not None:
        out[missing] = fill
    return ak.Array(ak.contents.NumpyArray(out))


def _code(dtype):
    return f"{dtype.kind}{dtype.itemsize}" if dtype.byteorder in "=|" else None


def _fill_dtype(layout_type, dtype, value):
    """the dtype of ak.fill_none on a probe of this layout type and content dtype, False when not plain numbers."""
    content = ak.contents.NumpyArray(np.zeros(1, dtype))
    if layout_type is ak.contents.IndexedOptionArray:
        probe = ak.contents.IndexedOptionArray(ak.index.Index64(np.array([0, -1], np.int64)), content)
    elif layout_type is ak.contents.ByteMaskedArray:
        probe = ak.contents.ByteMaskedArray(ak.index.Index8(np.array([1], np.int8)), content, valid_when=True)
    else:
        probe = ak.contents.UnmaskedArray(content)
    out = ak.fill_none(ak.Array(probe), value).layout
    return out.data.dtype if L.plain(out) and out.parameters == {} else False


# awkward function -> its fast path here (execute._apply)
def argsort(array, axis=-1, ascending=True, stable=True, **kwargs):
    """ak.argsort per row (stable: ties in their order, NaN first in both directions, as awkward 2.9)."""
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis) or stable is not True or ascending not in (True, False) \
            or s[1].dtype not in _ARG_DTYPES:
        return None
    offsets, data = s
    kernel = getattr(_hep, f"argsort_rows_{data.dtype.kind}{data.dtype.itemsize}")
    return wrap(offsets, kernel(offsets, data, not ascending))


_SUM_AS = {"b": np.int64, "i": np.int64, "u": np.uint64}


def sum_(array, axis=None, keepdims=False, mask_identity=False, **kwargs):
    """ak.sum(x, axis=1) of lists of numbers: per row, accumulated in order in the result type (float32 sums in
    float32, integers and booleans in int64 / uint64), as awkward's reducer."""
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis) or keepdims is not False or mask_identity is not False:
        return None
    offsets, data = s
    kind = data.dtype.kind
    if kind == "f" and data.dtype.itemsize in (4, 8):
        return ak.Array(ak.contents.NumpyArray(_hep.segment_sum(offsets, data)))
    if kind in _SUM_AS:  # two's complement: the int64 sum of the uint64 values is their uint64 sum, bit for bit
        out = _hep.segment_sum(offsets, data.astype(_SUM_AS[kind]).view(np.int64))
        return ak.Array(ak.contents.NumpyArray(out.view(_SUM_AS[kind])))
    return None


def _flags(data):
    if data.dtype == np.bool_:
        return data
    if data.dtype.kind in "iuf":
        return data != 0  # NaN is true, as awkward's any / all
    return None


def any_(array, axis=None, keepdims=False, mask_identity=False, **kwargs):
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis) or keepdims is not False or mask_identity is not False:
        return None
    flags = _flags(s[1])
    if flags is None:
        return None
    return ak.Array(ak.contents.NumpyArray(_hep.segment_any(flags, np.diff(s[0]))))


def all_(array, axis=None, keepdims=False, mask_identity=False, **kwargs):
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis) or keepdims is not False or mask_identity is not False:
        return None
    flags = _flags(s[1])
    if flags is None:
        return None
    return ak.Array(ak.contents.NumpyArray(~_hep.segment_any(~flags, np.diff(s[0]))))


def num(array, axis=1, **kwargs):
    s = simple(array)
    if kwargs or s is None or not _list_axis(axis):
        return None
    return ak.Array(ak.contents.NumpyArray(np.diff(s[0])))


FUNCTIONS = {ak.flatten: flatten, ak.local_index: local_index, ak.firsts: firsts, ak.argmax: argmax,
             ak.argmin: argmin, ak.argcombinations: argcombinations, ak.unflatten: unflatten,
             ak.fill_none: fill_none, ak.argsort: argsort, ak.sum: sum_, ak.any: any_, ak.all: all_, ak.num: num}


# ---------------------------------------------------------------- rows
def take(x, index):
    """x[index] (rows), as a contiguous array, or None."""
    s = simple(x)
    if s is None:
        return None
    offsets, data = s
    index = np.asarray(index, dtype=np.int64)
    if _native(data):
        return wrap(*_hep.take_rows(offsets, data, index))
    starts, counts = offsets[:-1][index], np.diff(offsets)[index]
    out = np.zeros(len(index) + 1, np.int64)
    np.cumsum(counts, out=out[1:])
    return wrap(out, data[_gather_index(starts, counts, out)])


def concat(pieces):
    """the rows of every piece one after the other, or None."""
    parts = [simple(p) for p in pieces]
    if any(p is None for p in parts):
        return None
    dtypes = {p[1].dtype for p in parts}
    if len(dtypes) != 1:
        return None
    offsets, shift = [np.zeros(1, np.int64)], 0
    for o, d in parts:
        offsets.append(o[1:] + shift)
        shift += len(d)
    return wrap(np.concatenate(offsets), np.concatenate([d for _, d in parts]))


def combine(a, b, from_b):
    """rows of len(from_b): where from_b, the next row of b, else the next row of a; or None."""
    sa, sb = simple(a), simple(b)
    if sa is None or sb is None or sa[1].dtype != sb[1].dtype:
        return None
    (oa, da), (ob, db) = sa, sb
    from_b = np.asarray(from_b, dtype=bool)
    if _native(da, db):
        return wrap(*_hep.combine_rows(oa, da, ob, db, from_b))
    counts = np.empty(len(from_b), np.int64)
    counts[~from_b] = np.diff(oa)
    counts[from_b] = np.diff(ob)
    starts = np.empty(len(from_b), np.int64)  # in the concatenation [da, db]
    starts[~from_b] = oa[:-1]
    starts[from_b] = ob[:-1] + len(da)
    out = np.zeros(len(from_b) + 1, np.int64)
    np.cumsum(counts, out=out[1:])
    return wrap(out, np.concatenate([da, db])[_gather_index(starts, counts, out)])
