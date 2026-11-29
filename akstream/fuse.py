"""Fusion of element-wise groups (compute(fuse=True), or AKSTREAM_FUSE=1).

Before a run, the graph's element-wise Call nodes (numpy ufuncs, operators, np.where, astype) are grouped: a node
joins the group of its consumers when every consumer is such a node, in the same space, affected by exactly the same
variations, and nothing else reads it (a result, a selection mask, a phase-1 comparison, a variation). A group's
outputs (the nodes read from outside) are rewritten in place, for the duration of the run, as one row-local Call of a
FusedGroup over the group's leaf inputs (a dict of outputs, each output a getitem of it, when it has several). The
engine sees ordinary nodes: phase 1 / 2, stacking and workers are unchanged, and a group is recomputed under
exactly the variations that recomputed its nodes before.

A FusedGroup runs as one akstream._core.exec Program (numpy's own inner loops, BLOCK rows at a time, no full-length
temporaries) when its leaves are numpy columns, scalars, or jagged columns of the plain layout with the same counts
(evaluated on their flat contents, as jagged.elementwise does). Anything else is evaluated node by node exactly as
the engine would (execute._apply), so the values are always those of the unfused graph, bit for bit.
"""
import operator
import os
from collections import defaultdict

import awkward as ak
import numpy as np

from . import jagged
from . import rows as R
from .graph import Call, Node, walk

from ._core import exec as _exec

BLOCK = int(os.environ.get("AKSTREAM_EXEC_BLOCK", 1024))
THREADS = int(os.environ.get("AKSTREAM_EXEC_THREADS", 1))
stats = defaultdict(int)  # native / fallback calls (diagnostics)

_OPERATOR_UFUNC = {
    operator.add: np.add, operator.sub: np.subtract, operator.mul: np.multiply, operator.truediv: np.true_divide,
    operator.floordiv: np.floor_divide, operator.mod: np.remainder, operator.and_: np.bitwise_and,
    operator.or_: np.bitwise_or, operator.xor: np.bitwise_xor, operator.lt: np.less, operator.le: np.less_equal,
    operator.gt: np.greater, operator.ge: np.greater_equal, operator.eq: np.equal, operator.ne: np.not_equal,
    operator.neg: np.negative, operator.invert: np.invert,
}
# ndarray ** scalar: numpy's fast_scalar_power (inexact arrays; integer arrays only for 2)
_POWER_FAST = {1: np.positive, -1: np.reciprocal, 0.5: np.sqrt, 2: np.square}

_CODES = {np.dtype(t): i for i, t in enumerate(["bool", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"])}
_INPUT, _CONST, _TEMP, _OUTPUT = 0, 1, 2, 3
_UFUNC, _CAST, _WHERE = 0, 1, 2


def _astype_fn():
    from .expr import _astype
    return _astype


def _fusable_fn(fn):
    if isinstance(fn, np.ufunc):
        return fn.nout == 1
    return fn in _OPERATOR_UFUNC or fn is operator.pow or fn is np.where or fn is _astype_fn()


def _is_const(x):
    return isinstance(x, (bool, int, float, np.bool_, np.integer, np.floating)) and not isinstance(x, Node)


def fusable(node):
    if not isinstance(node, Call) or node.kwargs or node.expensive or node.checkpoint or node.unaligned:
        return False
    if node.trigger or node.variations or not _fusable_fn(node.fn):
        return False
    if node.fn is _astype_fn():
        return len(node.args) == 2 and isinstance(node.args[0], Node) and isinstance(node.args[1], str)
    if node.fn is np.where and len(node.args) != 3:
        return False
    return all(isinstance(a, Node) or _is_const(a) for a in node.args) and any(isinstance(a, Node) for a in node.args)


# ---------------------------------------------------------------- grouping and rewriting
def rewrite(plan, results):
    """group the plan's element-wise nodes and rewrite the outputs of each group in place. Returns a function that
    restores the graph, or None when nothing was fused. Stats in fuse.last_rewrite."""
    order = walk([n for r in results for n in r.all_nodes()])
    consumers = defaultdict(list)
    external = set()
    for n in order:
        for c in n.inputs():
            if c is not None:
                consumers[c.id].append(n)
        for s in n.space.ancestors():
            if s.mask is not None:
                external.add(s.mask.id)
        if getattr(n, "trigger", None):
            external.update(t.id for t in n.trigger)
        if hasattr(n, "fields"):  # Zip: fields are touched lazily by record code
            external.update(f.id for f in n.fields.values())
    for r in results:
        external.update(n.id for n in r.all_nodes())
    for v, subst in plan.subst.items():
        external.update(subst)
        for alt in walk(list(subst.values())):
            external.add(alt.id)
            external.update(c.id for c in alt.inputs() if c is not None)
    for info in plan.fused.values():
        external.update(n.id for n in info.compare)
    signature = {}
    for v, ids in plan.affected.items():
        for i in ids:
            signature.setdefault(i, set()).add(v)
    sig = {n.id: frozenset(signature.get(n.id, ())) for n in order}
    ok = {n.id: fusable(n) for n in order}

    def internal(n):
        if not ok[n.id] or n.id in external or not consumers[n.id]:
            return False
        return all(ok[c.id] and c.space is n.space and sig[c.id] == sig[n.id] for c in consumers[n.id])

    parent = {}

    def find(i):
        while parent.get(i, i) != i:
            parent[i] = parent.get(parent[i], parent[i])
            i = parent[i]
        return i

    inner = set()
    for n in order:
        if internal(n):
            inner.add(n.id)
            for c in consumers[n.id]:
                a, b = find(n.id), find(c.id)
                if a != b:
                    parent[a] = b
    components = defaultdict(list)
    for n in order:
        if n.id in inner or (ok[n.id] and any(a.id in inner for a in n.inputs())):
            components[find(n.id)].append(n)
    groups = []
    for members in components.values():
        if len(members) >= 2:
            groups.extend(_convex_parts(members, order))
    saved = []
    nfused = 0
    for members in groups:
        if len(members) < 2:
            continue
        ids = {n.id for n in members}
        # outputs: read by anything outside the group (a node of another part of a split component included)
        outputs = [n for n in members if n.id in external or not consumers[n.id]
                   or any(c.id not in ids for c in consumers[n.id])]
        leaves, seen = [], set()
        for n in members:
            for a in n.args:
                if isinstance(a, Node) and a.id not in ids and a.id not in seen:
                    seen.add(a.id)
                    leaves.append(a)
        group = FusedGroup(members, leaves, outputs)
        space = outputs[0].space
        for o in outputs:
            saved.append((o, o.fn, o.args, o.kwargs, o._inputs, o.name))
        if len(outputs) == 1:
            o = outputs[0]
            o.fn, o.args, o.kwargs, o._inputs, o.name = group, tuple(leaves), {}, list(leaves), f"fused{len(members)}"
        else:
            g = Call(space, group, tuple(leaves), {}, name=f"fused{len(members)}")
            space.dataset.keep.append(group)
            for k, o in enumerate(outputs):
                o.fn, o.args, o.kwargs, o._inputs, o.name = operator.getitem, (g, f"o{k}"), {}, [g], "getitem"
        nfused += len(members)
    last_rewrite.clear()
    last_rewrite.update(groups=sum(1 for m in groups if len(m) >= 2), nodes=nfused, candidates=sum(ok.values()))
    if not saved:
        return None

    def restore():
        for o, fn, args, kwargs, inputs, name in saved:
            o.fn, o.args, o.kwargs, o._inputs, o.name = fn, args, kwargs, inputs, name
    return restore


last_rewrite = {}


def _convex_parts(members, order):
    """split a component into convex groups (no path leaves a group and comes back into it: as one node, such a group
    would depend on itself). level(n) = the number of times a path into n leaves and re-enters the component; nodes
    of one level form a convex group, and a level only depends on lower ones."""
    ids = {n.id for n in members}
    level, outside = {}, {}  # outside[x]: highest level a non-member x is reached from
    for n in order:
        if n.id in ids:
            lv = 0
            for a in n.inputs():
                if a is None:
                    continue
                if a.id in ids:
                    lv = max(lv, level[a.id])
                elif a.id in outside:
                    lv = max(lv, outside[a.id] + 1)
            level[n.id] = lv
        else:
            reach = [level[a.id] if a.id in ids else outside[a.id] for a in n.inputs()
                     if a is not None and (a.id in ids or a.id in outside)]
            if reach:
                outside[n.id] = max(reach)
    parts = defaultdict(list)
    for n in members:
        parts[level[n.id]].append(n)
    return list(parts.values())


# ---------------------------------------------------------------- a fused group
class FusedGroup:
    """the nodes of a group (in dependency order) as a function of its leaf values -> the outputs' values."""

    def __init__(self, members, leaves, outputs):
        index = {n.id: k for k, n in enumerate(members)}
        leaf_index = {n.id: k for k, n in enumerate(leaves)}

        def ref(a):
            if isinstance(a, Node):
                return ("n", index[a.id]) if a.id in index else ("l", leaf_index[a.id])
            return ("c", a)
        self.steps = [(n.fn, tuple(ref(a) for a in n.args)) for n in members]
        self.outputs = [index[o.id] for o in outputs]
        self.single = len(outputs) == 1
        self.nleaves = len(leaves)
        self.__name__ = f"fused{len(members)}"
        self._programs = {}

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_programs"] = {}
        return s

    def __call__(self, *leaves):
        out = None
        prepared = _prepare(leaves)  # None: leaves the program does not take (evaluated node by node)
        if prepared is not None:
            out = self._native(*prepared)
        if out is None:
            stats["fallback"] += 1
            out = self._python(leaves)
        else:
            stats["native"] += 1
        if self.single:
            return out[0]
        return {f"o{k}": v for k, v in enumerate(out)}

    def _python(self, leaves):
        """node by node, as the engine evaluates them (the reference)."""
        from .execute import _apply
        values = []
        for fn, refs in self.steps:
            args = [values[i] if kind == "n" else leaves[i] if kind == "l" else i for kind, i in refs]
            values.append(R.normalize(_apply(fn, args, {})))
        return [values[i] for i in self.outputs]

    def _native(self, kinds, flats, offsets, n):
        key = tuple(kinds)
        prog = self._programs.get(key, _MISSING)
        if prog is _MISSING:
            try:
                prog = self._programs[key] = _compile(self.steps, self.outputs, kinds)
            except _NotNative:
                prog = self._programs[key] = None
        if prog is None:
            return None
        program, out_dtypes = prog
        inputs = [flats[i] for i in range(len(flats)) if kinds[i][0] != "s"]
        outs = [np.empty(n, d) for d in out_dtypes]
        program.run(inputs, outs, n, THREADS)
        if offsets is not None:
            return [jagged.wrap(offsets, o) for o in outs]
        return outs


_MISSING = object()


class _NotNative(Exception):
    pass


def _prepare(leaves):
    """(kinds, flat leaf values, offsets or None, n) for the native path, or None.

    kinds[i]: ("r", dtype) a numpy column per row, ("o", dtype) the flat contents of a jagged column, ("s", value) a
    scalar (compiled as a constant). Jagged leaves must share their counts; per-row columns are then repeated over
    the objects (as jagged.elementwise broadcasts them)."""
    kinds, flats = [], []
    offsets = None
    nrows = None
    for v in leaves:
        if isinstance(v, np.ndarray):
            if v.ndim != 1 or v.dtype not in _CODES:
                return None
            if nrows is None:
                nrows = len(v)
            elif len(v) != nrows:
                return None
            kinds.append(["r", v.dtype])
            flats.append(v)
        elif isinstance(v, ak.Array):
            s = jagged.simple(v)
            if s is None or s[1].dtype not in _CODES:
                return None
            o, d = s
            if offsets is None:
                offsets = o
            elif len(o) != len(offsets) or not (o is offsets or np.array_equal(o, offsets)):
                return None
            if nrows is None:
                nrows = len(o) - 1
            elif len(o) - 1 != nrows:
                return None
            kinds.append(["o", d.dtype])
            flats.append(d)
        elif _is_const(v):
            kinds.append(["s", v])
            flats.append(None)
        else:
            return None
    if nrows is None:
        return None
    if offsets is not None:
        counts = None
        for i, k in enumerate(kinds):
            if k[0] == "r":
                if counts is None:
                    counts = np.diff(offsets)
                flats[i] = jagged.repeat(flats[i], counts)
        n = int(offsets[-1])
    else:
        n = nrows
    flats = [np.ascontiguousarray(f) if f is not None else None for f in flats]
    return [(k[0], k[1] if k[0] != "s" else (type(k[1]), k[1])) for k in kinds], flats, offsets, n


def _loop_index(uf, dtypes):
    for i, t in enumerate(uf.types):
        ins, outs = t.split("->")
        if len(ins) + len(outs) == len(dtypes) and all(np.dtype(c) == d for c, d in zip(ins + outs, dtypes)):
            return i
    raise _NotNative(f"no inner loop {uf.__name__} {dtypes}")


def _resolve_arg(x):
    """the argument as ufunc.resolve_dtypes wants it: a dtype, or the Python type of a weak scalar."""
    if isinstance(x, np.ndarray):
        return x.dtype
    if isinstance(x, (bool, np.bool_)):
        return np.dtype(bool)
    if type(x) in (int, float):
        return type(x)
    if isinstance(x, np.generic):
        return x.dtype
    raise _NotNative(type(x))


def _compile(steps, outputs, kinds):
    """the Program of a group for the given leaf kinds, and the output dtypes. Raises _NotNative."""
    jagged_mode = any(k[0] == "o" for k in kinds)
    # level: does the node see a jagged argument in the unfused graph (jagged.elementwise semantics)?
    level = []
    dtype = []  # per node
    slots = []
    leaf_slot = {}
    instrs = []
    value_slot = []  # per node: slot index
    last_use = {}  # slot -> last instruction reading it
    out_pos = {i: k for k, i in enumerate(outputs)}

    def new_slot(kind, index, itemsize, value=b""):
        slots.append((kind, index, itemsize, value))
        return len(slots) - 1

    ninputs = 0
    for k, kd in enumerate(kinds):
        if kd[0] in ("r", "o"):
            leaf_slot[k] = new_slot(_INPUT, ninputs, kd[1].itemsize)
            ninputs += 1

    def arg_info(kind, i):
        """(example value for numpy, slot or None, dtype or None, is object level)"""
        if kind == "n":
            return np.empty(0, dtype[i]), value_slot[i], dtype[i], level[i]
        if kind == "l":
            kd = kinds[i]
            if kd[0] == "s":
                return kd[1][1], None, None, False
            return np.empty(0, kd[1]), leaf_slot[i], kd[1], kd[0] == "o"
        return i, None, None, False

    def const_slot(value, dt):
        try:
            with np.errstate(all="raise"):
                arr = np.asarray(value).astype(dt) if isinstance(value, np.generic) or np.ndim(value) else \
                    np.array(value, dtype=dt)
        except (OverflowError, FloatingPointError, ValueError, TypeError) as err:
            raise _NotNative(err) from err
        return new_slot(_CONST, 0, dt.itemsize, arr.tobytes())

    temp_slots = []

    def temp(dt):
        s = new_slot(_TEMP, -1, dt.itemsize)
        temp_slots.append(s)
        return s

    def cast_to(slot, src, dst):
        if src == dst:
            return slot
        t = temp(dst)
        instrs.append([_CAST, None, 0, [slot, t], _CODES[src], _CODES[dst]])
        return t

    for idx, (fn, refs) in enumerate(steps):
        infos = [arg_info(kind, i) for kind, i in refs]
        obj = any(inf[3] for inf in infos)
        examples = [inf[0] for inf in infos]
        if obj and fn is np.where:  # jagged.elementwise: Python scalars as 64-bit values
            examples = [np.asarray(e) if np.isscalar(e) else e for e in examples]
        with np.errstate(all="ignore"):
            try:
                out = fn(*examples)
            except Exception as err:  # noqa: BLE001
                raise _NotNative(err) from err
        if not isinstance(out, np.ndarray) or out.ndim != 1 or out.dtype not in _CODES:
            raise _NotNative(f"{fn} gives {type(out)}")
        odt = out.dtype
        dst = new_slot(_OUTPUT, out_pos[idx], odt.itemsize) if idx in out_pos else temp(odt)
        if fn is np.where:
            (c, cs, cdt, _), (a, as_, adt, _), (b, bs, bdt, _) = infos
            if cs is None:
                raise _NotNative("constant condition")
            cs = cast_to(cs, cdt, np.dtype(bool))
            ex = examples
            sa = cast_to(as_, adt, odt) if as_ is not None else const_slot(ex[1], odt)
            sb = cast_to(bs, bdt, odt) if bs is not None else const_slot(ex[2], odt)
            instrs.append([_WHERE, None, 0, [cs, sa, sb, dst], odt.itemsize, 0])
        elif fn is _astype_fn():
            (x, xs, xdt, _), _unused = infos
            instrs.append([_CAST, None, 0, [xs, dst], _CODES[xdt], _CODES[odt]])
        else:
            uf = fn if isinstance(fn, np.ufunc) else _OPERATOR_UFUNC.get(fn)
            use = infos
            if fn is operator.pow:
                base, expo = infos
                if base[1] is None:
                    raise _NotNative("scalar base")
                e = expo[0]
                uf = np.power
                if expo[1] is None and type(e) in (int, float) and not isinstance(e, bool):
                    if base[2].kind in "fc" and e in _POWER_FAST:
                        uf, use = _POWER_FAST[e], [base]
                    elif base[2].kind in "iu" and e == 2:
                        uf, use = np.square, [base]
                elif expo[1] is None:
                    raise _NotNative("numpy scalar exponent")
            try:
                loop = uf.resolve_dtypes(tuple(_resolve_arg(u[0]) for u in use) + (None,) * uf.nout)
            except Exception as err:  # noqa: BLE001
                raise _NotNative(err) from err
            if loop[-1] != odt:
                raise _NotNative(f"{uf.__name__}: loop {loop} != {odt}")
            li = _loop_index(uf, loop)
            ins = []
            for u, ldt in zip(use, loop[:uf.nin]):
                ins.append(cast_to(u[1], u[2], ldt) if u[1] is not None else const_slot(u[0], ldt))
            instrs.append([_UFUNC, uf, li, ins + [dst], 0, 0])
        value_slot.append(dst)
        dtype.append(odt)
        level.append(obj)
    # temporaries: one buffer per live value (reused after the value's last read)
    for k, ins in enumerate(instrs):
        for s in ins[3][:-1]:
            last_use[s] = k
    free, nbuf = [], 0
    assigned = {}
    pending = defaultdict(list)  # instruction -> temp slots whose last read it is
    for s, k in last_use.items():
        if slots[s][0] == _TEMP:
            pending[k].append(s)
    for k, ins in enumerate(instrs):
        out = ins[3][-1]
        if slots[out][0] == _TEMP and out not in assigned:
            assigned[out] = free.pop() if free else nbuf
            if assigned[out] == nbuf:
                nbuf += 1
        for s in pending.get(k, ()):
            if s in assigned:
                free.append(assigned[s])
    final = []
    for s, (kind, index, itemsize, value) in enumerate(slots):
        if kind == _TEMP:
            index = assigned.get(s, 0)
        final.append((kind, index, itemsize, value))
    program = _exec.Program(final, [tuple(i) for i in instrs], nbuf, BLOCK)
    out_dtypes = [dtype[i] for i in outputs]
    if not jagged_mode and any(level[i] for i in outputs):
        raise _NotNative("level")
    if jagged_mode and not all(level[i] for i in outputs):
        raise _NotNative("a per-row output in a jagged group")
    return program, out_dtypes
