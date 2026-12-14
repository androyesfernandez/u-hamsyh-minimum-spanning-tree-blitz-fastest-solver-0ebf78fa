"""Minimum spanning tree weight, exact integer arithmetic throughout.

Reads the single input file from MAKEFUN_INPUT_DIR (fallback /input) and
writes the answer to MAKEFUN_OUTPUT_DIR (fallback /output) as
<stem>.out, one integer line.  The input is "n m" followed by m lines
"u v w"; the answer is the exact MST weight, or -1 when the graph is
disconnected (0 for a single vertex).

Strategy, in branch order: a C-level JSON scanner parses the whole file
into one flat int list; dense inputs go through a sampled bottleneck
threshold filter with a Boruvka finish (or a sorted remainder scan);
concentrated small weights use counting buckets; zero-heavy inputs
partition zero edges first; a narrow band checks for an isolated vertex
before sorting; everything else sorts edge indices by weight and scans
with union-find (plain negated-size climb when accept-heavy, label
small-to-large otherwise).  Every branch is exact Kruskal/Boruvka logic:
loops and multi-edges are never skipped or deduplicated, zero weights
are ordinary edges, and totals are Python ints with no float anywhere.
"""

import gc
import os

gc.disable()

_TABLE = bytes.maketrans(b" \n", b",,")


class _ScannerContext:
    __slots__ = (
        "object_hook",
        "object_pairs_hook",
        "parse_int",
        "parse_float",
        "parse_constant",
        "strict",
        "memo",
    )

    def __init__(self):
        self.object_hook = None
        self.object_pairs_hook = None
        self.parse_int = int
        self.parse_float = float
        self.parse_constant = None
        self.strict = True
        self.memo = {}


try:
    import _json

    _scanner = _json.make_scanner(_ScannerContext())
except Exception:
    _scanner = None


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(indir)[0]
    with open(os.path.join(indir, name), "rb") as fh:
        data = fh.read()

    nl = data.find(b"\n")
    head = data if nl < 0 else data[:nl]
    first, second = head.split()
    n = int(first)
    m = int(second)

    if n <= 1:
        answer = 0
    elif m < n - 1:
        answer = -1
    else:
        answer = solve(n, m, data)

    stem = name.rsplit(".", 1)[0] if "." in name else name
    if not os.path.isdir(outdir):
        os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, stem + ".out"), "wb") as fh:
        fh.write(str(answer).encode())
        fh.write(b"\n")


def solve(n, m, data):
    # ---- parse: one flat list of ints via the C scanner -------------
    body = data.rstrip(b"\n").translate(_TABLE)
    vals = None
    if _scanner is not None:
        try:
            vals = _scanner(b"[" + body + b"]".decode(), 0)[0]
        except Exception:
            vals = None
    if vals is None:
        try:
            import json

            vals = json.loads(b"[" + body + b"]")
        except Exception:
            vals = list(map(int, data.split()))
    us = vals[2::3]
    vs = vals[3::3]
    ws = vals[4::3]
    need = n - 1

    # ---- nested scanners (one call per branch, loop stays local) ----
    def scan_label(order):
        """Kruskal scan with label small-to-large union-find."""
        label = list(range(n))
        members = [None] * n
        total = 0
        got = 0
        for i in order:
            lu = label[us[i]]
            lv = label[vs[i]]
            if lu == lv:
                continue
            mu = members[lu]
            mv = members[lv]
            size_u = len(mu) if mu is not None else 1
            size_v = len(mv) if mv is not None else 1
            if size_u < size_v:
                lu, lv = lv, lu
                mu, mv = mv, mu
            small = mv if mv is not None else [lv]
            for x in small:
                label[x] = lu
            if mu is None:
                members[lu] = [lu] + small
            else:
                mu.extend(small)
            members[lv] = None
            total += ws[i]
            got += 1
            if got == need:
                break
        return total, got

    def scan_climb(order, parent, total, got):
        """Plain negated-size climb, no path halving (accept-heavy)."""
        for i in order:
            ru = us[i]
            while parent[ru] >= 0:
                ru = parent[ru]
            rv = vs[i]
            while parent[rv] >= 0:
                rv = parent[rv]
            if ru == rv:
                continue
            if parent[ru] > parent[rv]:
                ru, rv = rv, ru
            parent[ru] += parent[rv]
            parent[rv] = ru
            total += ws[i]
            got += 1
            if got == need:
                break
        return total, got

    def scan_dense(order, parent, total, got):
        """Negated-size climb plus same-parent fast reject and
        endpoint compression (dense branch only)."""
        for i in order:
            u = us[i]
            v = vs[i]
            if u == v:
                continue
            pu = parent[u]
            pv = parent[v]
            if pu >= 0 and (pu == pv or pu == v):
                continue
            if pv == u:
                continue
            ru = u
            while parent[ru] >= 0:
                ru = parent[ru]
            rv = v
            while parent[rv] >= 0:
                rv = parent[rv]
            if u != ru:
                parent[u] = ru
            if v != rv:
                parent[v] = rv
            if ru == rv:
                continue
            if parent[ru] > parent[rv]:
                ru, rv = rv, ru
            parent[ru] += parent[rv]
            parent[rv] = ru
            total += ws[i]
            got += 1
            if got == need:
                break
        return total, got

    # ---- sample ------------------------------------------------------
    step = m // 1024 or 1
    sample = ws[::step]
    smax = max(sample)

    # ---- dense: bottleneck threshold filter + Boruvka finish --------
    if m > 8 * n and m > 20000:
        big = sorted(ws[::max(1, m // 8192)])
        target = min(max(4 * n, m // 40), m // 4)
        pos = target * len(big) // m
        if pos >= len(big):
            pos = len(big) - 1
        thresh = big[pos]
        cand = [i for i, w in enumerate(ws) if w <= thresh]
        cand.sort(key=ws.__getitem__)
        parent = [-1] * n
        total, got = scan_dense(cand, parent, 0, 0)
        if got == need:
            return total
        if n - got <= 32:
            # Boruvka finish over all edges from the current forest.
            while got < need:
                comp = [0] * n
                for x in range(n):
                    r = x
                    while parent[r] >= 0:
                        r = parent[r]
                    comp[x] = r
                best = {}
                for i in range(m):
                    lu = comp[us[i]]
                    lv = comp[vs[i]]
                    if lu == lv:
                        continue
                    key = (ws[i], i)
                    cur = best.get(lu)
                    if cur is None or key < cur:
                        best[lu] = key
                    cur = best.get(lv)
                    if cur is None or key < cur:
                        best[lv] = key
                added = 0
                seen_edges = set()
                for w, i in best.values():
                    if i in seen_edges:
                        continue
                    seen_edges.add(i)
                    ru = us[i]
                    while parent[ru] >= 0:
                        ru = parent[ru]
                    rv = vs[i]
                    while parent[rv] >= 0:
                        rv = parent[rv]
                    if ru == rv:
                        continue
                    if parent[ru] > parent[rv]:
                        ru, rv = rv, ru
                    parent[ru] += parent[rv]
                    parent[rv] = ru
                    total += w
                    got += 1
                    added += 1
                    if got == need:
                        break
                if added == 0:
                    return -1
            return total
        rest = [i for i, w in enumerate(ws) if w > thresh]
        rest.sort(key=ws.__getitem__)
        total, got = scan_dense(rest, parent, total, got)
        return total if got == need else -1

    # ---- bucket: concentrated small weights --------------------------
    if smax <= 3:
        wmax = max(ws)
        if wmax <= 7:
            buckets = [[] for _ in range(wmax + 1)]
            for i, w in enumerate(ws):
                buckets[w].append(i)
            order = []
            for bucket in buckets:
                order.extend(bucket)
            total, got = scan_label(order)
            return total if got == need else -1

    # ---- zero-heavy: partition zeros, sort only the rest -------------
    if sample.count(0) * 10 >= len(sample):
        zeros = []
        rest = []
        for i, w in enumerate(ws):
            if w == 0:
                zeros.append(i)
            else:
                rest.append(i)
        rest.sort(key=ws.__getitem__)
        total, got = scan_label(zeros + rest)
        return total if got == need else -1

    # ---- isolated vertex, narrow band, before any sort ---------------
    if 5 * n < 2 * m < 6 * n:
        seen = set(us)
        seen.update(vs)
        if len(seen) < n:
            return -1

    # ---- default: index sort + union-find ----------------------------
    order = sorted(range(m), key=ws.__getitem__)
    if 5 * n > 3 * m:
        total, got = scan_climb(order, [-1] * n, 0, 0)
    else:
        total, got = scan_label(order)
    return total if got == need else -1


if __name__ == "__main__":
    main()
