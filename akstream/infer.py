"""The type of a lazy column without reading data: its nodes evaluated on zero-length inputs (numpy / awkward arrays of
no rows with the branches' types), with the real functions. Tells a row mask (one boolean per row, x[mask] is a
selection) from a jagged mask (x[mask] keeps objects), and the dimension of a column. Unknown when a function cannot
run on empty inputs or is a user function (aks.apply, aks.onnx: not run at booking time)."""
import awkward as ak
import numpy as np

from . import rows as R
from .graph import Call, Scalar, Source, Take, Zip, resolve


class Unknown(Exception):
    pass


def empty_value(node):
    """the value of `node` on zero rows (memoised per dataset); raises Unknown."""
    cache = node.space.dataset.cache
    k = ("empty", node.id)
    if k in cache:
        v = cache[k]
        if v is _UNKNOWN:
            raise Unknown(node)
        return v
    try:
        v = _empty(node)
    except Unknown:
        cache[k] = _UNKNOWN
        raise
    except Exception as err:  # noqa: BLE001 (a function that does not run on empty inputs)
        cache[k] = _UNKNOWN
        raise Unknown(node) from err
    cache[k] = v
    return v


_UNKNOWN = object()


def _empty(node):
    if isinstance(node, Source):
        dtype = node.dtype if node.dtype is not None else node.space.dataset.dtypes.get(node.branch)
        if dtype is None:
            raise Unknown(node)
        flat = np.empty(0, np.dtype(dtype))
        return ak.unflatten(flat, np.empty(0, np.int64)) if node.jagged else flat
    if isinstance(node, Scalar):
        return 1.0
    if isinstance(node, Take):
        return empty_value(node.parent)
    if isinstance(node, Zip):
        from .execute import make_record
        fields = {f: (lambda n=n: empty_value(n)) for f, n in node.fields.items()}
        first = empty_value(next(iter(node.fields.values()))) if node.fields else None
        counts = None if first is None or isinstance(first, np.ndarray) else np.empty(0, np.int64)
        return make_record(fields, 0, counts, {})
    if isinstance(node, Call):
        if node.expensive:  # user functions: not run at booking time
            raise Unknown(node)
        from .execute import _apply
        args, kwargs = resolve(node.args, empty_value), resolve(node.kwargs, empty_value)
        return R.normalize(_apply(node.fn, args, kwargs))
    raise Unknown(node)


def is_row_mask(node):
    """True if `node` is one boolean per row (None counting as False), False if not, None if unknown."""
    try:
        v = empty_value(node)
    except Unknown:
        return None
    if isinstance(v, np.ndarray):
        return v.ndim == 1 and v.dtype == np.bool_
    if isinstance(v, ak.Array):
        if v.ndim != 1:
            return False
        layout = v.layout
        while layout.is_option or layout.is_indexed:
            layout = layout.content
        return isinstance(layout, ak.contents.NumpyArray) and layout.dtype == np.bool_
    return False


def ndim(node):
    """the number of dimensions of a column (1: one value per row, 2: a list per row, ...), None if unknown."""
    try:
        v = empty_value(node)
    except Unknown:
        return None
    return getattr(v, "ndim", None)
