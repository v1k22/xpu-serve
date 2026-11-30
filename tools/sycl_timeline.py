#!/usr/bin/env python3
"""Where a program's device time goes, from an XS_SYCL_TIMELINE file, against each op's floor.

    XS_SYCL_TIMELINE=tl.tsv xpu-serve bench <policy> --cameras 3 --runs 6
    tools/sycl_timeline.py tl.tsv [--tflops 61] [--gbps 113] [--top 30] [--csv out.csv]

An op's time runs from the end of the previous op's last kernel to the end of its own, so its other kernels and the
device's gaps between kernels count to it, and the ops add up to the run's span on the device. "last" is the op's last
kernel alone. The floor is the op's flops at --tflops or its bytes at --gbps, whichever is longer: matmuls and
attention by their math, every other op by the bytes it reads and writes. Medians over the runs in the file.
Timestamps cost the device a few microseconds a kernel: the span is longer than an untimed run.
"""
import argparse
import collections
import csv
import statistics

BYTES = {"f32": 4, "f16": 2, "bf16": 2, "i32": 4, "i64": 8, "u8": 1, "i8": 1}


def parse_shapes(text):
    ins, out = text.split("->")

    def one(t):
        dims, dt = t.rsplit(":", 1)
        return [int(x) for x in dims.split("x") if x], dt

    return [one(t) for t in ins.split()], one(out.strip())


def numel(dims):
    n = 1
    for x in dims:
        n *= x
    return n


def size(dims, dt):
    return numel(dims) * BYTES.get(dt, 1)  # quantized weights: about a byte an element or less


def cost(key, shapes):
    """(flops, bytes) of one op."""
    ins, (od, odt) = shapes
    moved = sum(size(d, t) for d, t in ins) + size(od, odt)
    if key.startswith("GeGLU"):  # x, Wg, Wu: two GEMMs
        k = ins[0][0][-1]
        return 4.0 * (numel(ins[0][0]) // k) * k * ins[1][0][0], moved
    if key.startswith("MatMul"):
        x, w = (ins[1], ins[2]) if key.startswith("MatMul+Add") else (ins[0], ins[1])
        k = x[0][-1]
        m = numel(x[0]) // k
        n = w[0][0] if w[0][-1] == k else w[0][-1]
        return 2.0 * m * k * n, moved
    if key.startswith("Attention") and len(ins) >= 3:
        q, kk = ins[0][0], ins[1][0]
        return 4.0 * q[0] * kk[0] * numel(q[1:]), moved
    return 0.0, moved


def stage(label):
    head = label.split(".", 1)[0]
    return "step" if head.startswith("step") else head or "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv")
    ap.add_argument("--tflops", type=float, default=61.0, help="matrix-engine peak (f16)")
    ap.add_argument("--gbps", type=float, default=113.0, help="memory bandwidth")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--csv", help="every group, for a spreadsheet")
    a = ap.parse_args()

    runs = collections.defaultdict(list)
    with open(a.tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 7:
                runs[int(p[0])].append((int(p[1]), p[2], p[3], p[4], int(p[5]), int(p[6])))
    ops = collections.defaultdict(lambda: {"ms": [], "last": []})
    spans = []
    for rows in runs.values():
        rows.sort(key=lambda r: r[5])
        prev = rows[0][4]
        for node, label, key, shapes, start, end in rows:
            op = ops[node]
            op["ms"].append((end - prev) / 1e6)
            op["last"].append((end - start) / 1e6)
            op["meta"] = (label, key, shapes)
            prev = end
        spans.append((rows[-1][5] - rows[0][4]) / 1e6)

    groups = collections.defaultdict(lambda: collections.Counter())
    stages = collections.defaultdict(collections.Counter)
    for op in ops.values():
        label, key, shapes = op["meta"]
        ms, last = statistics.median(op["ms"]), statistics.median(op["last"])
        flops, moved = cost(key, parse_shapes(shapes))
        floor = max(flops / (a.tflops * 1e12), moved / (a.gbps * 1e9)) * 1e3
        st = stage(label)
        g = groups[(st, key)]
        g.update({"ms": ms, "last": last, "n": 1, "flops": flops, "bytes": moved, "floor": floor})
        kind = key.split(" ", 1)[0]
        kind = kind if kind in ("MatMul", "MatMul+Add", "GeGLU", "Attention") else "other"
        stages[st].update({"ms": ms, "floor": floor, kind: ms})

    print(f"{len(runs)} runs, device span {statistics.median(spans):.2f} ms, {len(ops)} ops with kernels")
    print(f"\nby stage (ms; floor at {a.tflops:g} TFLOPS / {a.gbps:g} GB/s)")
    for st, c in sorted(stages.items(), key=lambda kv: -kv[1]["ms"]):
        kinds = "  ".join(f"{k} {c[k]:.1f}" for k in ("MatMul", "MatMul+Add", "GeGLU", "Attention", "other") if c[k])
        print(f"  {st:10s} {c['ms']:8.2f}  floor {c['floor']:7.2f}   {kinds}")

    rows = []
    for (st, key), g in groups.items():
        sec = g["ms"] * 1e-3
        rows.append((g["ms"] - g["floor"], st, key, int(g["n"]), g["ms"], g["floor"], g["last"],
                     g["flops"] / sec / 1e12 if sec else 0.0, g["bytes"] / sec / 1e9 if sec else 0.0))
    rows.sort(reverse=True)
    print(f"\ntop {a.top} by ms above the floor")
    print(f"  {'excess':>7s}  {'stage':10s} {'op':44s} {'ops':>5s} {'ms':>8s} {'floor':>7s} {'last':>7s} "
          f"{'TFLOPS':>6s} {'GB/s':>6s}")
    for ex, st, key, n, ms, fl, last, tf, bw in rows[: a.top]:
        print(f"  {ex:7.2f}  {st:10s} {key[:44]:44s} {n:5d} {ms:8.2f} {fl:7.2f} {last:7.2f} {tf:6.1f} {bw:6.1f}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["excess_ms", "stage", "op", "ops", "ms", "floor_ms", "last_kernel_ms", "tflops", "gbps"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
