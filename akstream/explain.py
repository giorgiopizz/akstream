"""aks.explain: the plan compute() would run, as text (as polars' LazyFrame.explain): what is read, the graph after the
element-wise fusion, the selections, the results, the variations, and the opaque calls (user functions that did not
trace into lazy operations, ONNX models, correctionlib corrections). analyze=True also runs it and adds what each
opaque call cost (rows and seconds, nominal and under the variations), as EXPLAIN ANALYZE.
"""
from collections import Counter

from .graph import Call, Scalar, Source, Take, Zip, walk

_KINDS = {"apply": "user function", "onnx": "ONNX model", "correction": "correctionlib", "kernel": "element-wise kernel"}


def explain(*results, analyze=False, verbose=False, **compute_options):
    """the plan of compute(*results) as a string (print it). verbose: every node, in evaluation order. analyze: run
    compute(*results, **compute_options) and add the timings and the opaque calls' rows and seconds (validate=...
    would count the brute-force checks too)."""
    from . import engine
    from . import fuse as _fuse
    flat = engine.flatten_results([x for r in results for x in (r if isinstance(r, (list, tuple)) else [r])])
    if not flat:
        raise ValueError("aks.explain: give the results to explain (histograms, sums, to_root, ...)")
    plan = engine.Plan(flat)
    restore = _fuse.rewrite(plan, flat)
    try:
        if restore is not None:
            plan = engine.Plan(flat)
        text = _describe(plan, flat, verbose, dict(_fuse.last_rewrite) if restore is not None else {})
    finally:
        if restore is not None:
            restore()
    if analyze:
        engine.compute(*flat, **compute_options)
        text += _analysis(engine.last_stats)
    return text


def _describe(plan, results, verbose, fused):
    order = walk([n for r in results for n in r.all_nodes()])
    alt = [n for n in plan.every_node.values() if n.id not in {m.id for m in order}]
    spaces = _spaces([n.space for n in plan.every_node.values()] + [r.space for r in results])
    lines = ["akstream plan"]
    chunks = plan.dataset.chunks()
    entries = sum(b - a for _, a, b in chunks)
    files = len({p for p, _, _ in chunks})
    lines.append(f"  input: {files} file{'s' * (files != 1)}, {entries:,} entries in {len(chunks)} chunk"
                 f"{'s' * (len(chunks) != 1)}")
    pre = plan.prefetch
    lines.append(f"  read in bulk: {len(pre)} branches" + (f": {_list(pre, 12)}" if pre else ""))
    kinds = Counter(_kind(n) for n in order)
    graph = ", ".join(f"{k}: {v}" for k, v in kinds.most_common())
    lines.append(f"  graph: {len(order)} nodes ({graph}), {len(spaces) - 1} selection{'s' * (len(spaces) != 2)}"
                 + (f"; {len(alt)} more in the variations' alternatives" if alt else ""))
    if fused.get("groups"):
        lines.append(f"  fused: {fused['nodes']} element-wise nodes run as {fused['groups']} block programs")
    if len(spaces) > 1:
        lines.append("  selections:")
        for s, name in spaces.items():
            if s.parent is not None:
                m = s.mask
                shown = m.inputs()[0] if isinstance(m, Call) and m.name == "mask" and m.inputs() else m
                lines.append(f"    {name} = {spaces[s.parent]}[n{shown.id} {shown.label()}]")
    lines.append(f"  results ({len(results)}):")
    for r in results:
        lines.append(f"    {_result(r, spaces)}")
    lines += _variations(plan)
    lines += _opaque(plan, spaces)
    if verbose:
        lines.append("  nodes (evaluation order):")
        for n in order:
            lines.append("    " + _node(n, spaces))
        if alt:
            lines.append("  nodes of the alternatives:")
            for n in alt:
                lines.append("    " + _node(n, spaces))
    return "\n".join(lines) + "\n"


def _spaces(of):
    spaces = {}
    for space in of:
        for s in reversed(list(space.ancestors())):
            if s not in spaces:
                spaces[s] = f"S{len(spaces)}"
    return spaces


def _kind(n):
    if n.opaque is not None:
        return "opaque calls"
    if isinstance(n, Call) and n.name.startswith("fused"):
        return "fused groups"
    return {Source: "branches", Call: "calls", Take: "takes", Zip: "records", Scalar: "scalars"}.get(type(n), "other")


def _list(names, k):
    names = list(names)
    return ", ".join(names[:k]) + (f", ... (+{len(names) - k})" if len(names) > k else "")


def _result(r, spaces):
    what = type(r).__name__
    name = getattr(r, "name", None)
    columns = [c for c in getattr(r, "columns", ()) or () if c is not None]
    out = what + (f" {name!r}" if name else "")
    if columns:
        out += "(" + ", ".join(f"n{c.id} {c.label()}" for c in columns) + ")"
    weight = getattr(r, "weight", None)
    if weight is not None:
        out += f", weight n{weight.id} {weight.label()}"
    out += f", on {spaces.get(r.space, '?')}"
    names = getattr(r, "variation_names", None) if r.variations is not None else None
    if names:
        out += f", {len(names)} variations"
    return out


def _variations(plan):
    if not plan.variations:
        return []
    passes = len(plan.batches)
    lines = [f"  variations ({len(plan.variations)}, in {passes} pass{'es' * (passes != 1)}; stacked: the variations "
             f"replacing the same branches):"]
    opaque = {i for i, n in plan.every_node.items() if n.opaque is not None}
    for batch in plan.batches:
        v = batch[0]
        info = plan.fused[v]
        replaced = sorted(n.branch if isinstance(n, Source) else f"n{n.id} {n.label()}"
                          for n in (plan.by_id[i] for i in plan.subst[v]))
        reached = sorted({plan.every_node[i].name for i in plan.affected[v] & opaque})
        how = f"compared with nominal at {len(info.compare)} node{'s' * (len(info.compare) != 1)}"
        if info.direct:
            how += " (a chunk where its inputs move on most rows: recomputed whole, the direct pass)"
        names = _list(batch, 4)
        lines.append(f"    {names}: replace {_list(replaced, 4)}; {len(plan.affected[v])} nodes affected, {how}"
                     + (f"; reaches {_list(reached, 4)}" if reached else ""))
    return lines


def _opaque(plan, spaces):
    nodes = [n for n in plan.every_node.values() if n.opaque is not None]
    if not nodes:
        return ["  opaque calls: none (every node is an akstream operation)"]
    lines = [f"  opaque calls ({len(nodes)}): not fused, recomputed whole on the rows a variation changes"]
    varied = {}
    for ids in plan.affected.values():
        for i in ids:
            varied[i] = varied.get(i, 0) + 1
    groups = {}  # the same function called several times (per muon, per systematic): one line
    for n in nodes:
        groups.setdefault((n.name, n.opaque, getattr(n, "trace_error", None)), []).append(n)
    for (name, kind, why), group in groups.items():
        n = group[0]
        reached = max(varied.get(m.id, 0) for m in group)
        where = sorted({spaces.get(m.space, "?") for m in group})
        times = f" x{len(group)} (" + _list([f"n{m.id}" for m in group], 6) + ")" if len(group) > 1 else f" n{n.id}"
        line = (f"    {name}{times} ({_KINDS.get(kind, kind)}): {len(n.inputs())} inputs, on {', '.join(where)}, "
                f"reached by {reached} variation{'s' * (reached != 1)}")
        if kind == "apply" and why:
            line += f"\n      did not trace ({why}): write it with lazy columns"
        lines.append(line)
    return lines


def _node(n, spaces):
    inputs = ", ".join(f"n{c.id}" for c in n.inputs() if c is not None)
    flags = [f for f, on in (("opaque", n.opaque is not None), ("expensive", n.expensive),
                             ("checkpoint", n.checkpoint), ("unaligned", n.unaligned)) if on]
    flags += [f"varied: {_list(n.variations, 3)}"] if n.variations else []
    return (f"n{n.id} {n.kind} {n.label()} ({spaces.get(n.space, '?')})" + (f" <- {inputs}" if inputs else "")
            + (f"  [{'; '.join(flags)}]" if flags else ""))


def _analysis(stats):
    lines = ["  analyze:"]
    lines.append(f"    {int(stats.get('entries', 0)):,} entries in {int(stats.get('chunks', 0))} chunks, wall "
                 f"{stats.get('wall', 0):.2f} s: read {stats.get('read', 0):.2f} s, nominal {stats.get('nominal', 0):.2f}"
                 f" s, variations {stats.get('variations', 0):.2f} s")
    for i, o in sorted(stats.get("opaque", {}).items()):
        nom, var = o.get("nominal_rows", 0), o.get("variation_rows", 0)
        share = f" ({var / nom:.0%} of nominal)" if nom else ""
        lines.append(f"    n{i} {o['name']}: nominal {int(nom):,} rows {o.get('nominal_seconds', 0):.3f} s, variations "
                     f"{int(var):,} rows{share} {o.get('variation_seconds', 0):.3f} s")
    return "\n".join(lines) + "\n"
