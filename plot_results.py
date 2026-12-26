#!/usr/bin/env python3
"""Create PNG benchmark charts from results/benchmark_results.csv."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "benchmark_results.csv"
OUT = ROOT / "results"
if not CSV.exists():
    raise SystemExit(f"Missing {CSV}. Run the benchmark first.")
with CSV.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise SystemExit("The benchmark CSV is empty.")
for r in rows:
    for key in ("N", "threads"):
        r[key] = int(r[key])
    for key in ("t_seq", "t_par", "speedup", "efficiency", "gflops"):
        r[key] = float(r[key])

methods = sorted({r["method"] for r in rows})
sizes = sorted({r["N"] for r in rows})
threads = sorted({r["threads"] for r in rows})

# Speedup by method and matrix size; each panel is a separate figure.
for n in sizes:
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        subset = sorted((r for r in rows if r["N"] == n and r["method"] == method), key=lambda x: x["threads"])
        ax.plot([r["threads"] for r in subset], [r["speedup"] for r in subset], marker="o", label=method)
    ax.plot(threads, threads, linestyle="--", label="Ideal linear speedup")
    ax.set(title=f"Speedup vs thread count (N={n})", xlabel="OpenMP threads", ylabel="Speedup (sequential / parallel)")
    ax.set_xticks(threads); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / f"speedup_N{n}.png", dpi=160); plt.close(fig)

for n in sizes:
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        subset = sorted((r for r in rows if r["N"] == n and r["method"] == method), key=lambda x: x["threads"])
        ax.plot([r["threads"] for r in subset], [100*r["efficiency"] for r in subset], marker="o", label=method)
    ax.set(title=f"Parallel efficiency vs thread count (N={n})", xlabel="OpenMP threads", ylabel="Efficiency (%)")
    ax.set_xticks(threads); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / f"efficiency_N{n}.png", dpi=160); plt.close(fig)

# Runtime comparison at the largest tested size.
n = max(sizes)
fig, ax = plt.subplots(figsize=(8, 5))
for method in methods:
    subset = sorted((r for r in rows if r["N"] == n and r["method"] == method), key=lambda x: x["threads"])
    ax.plot([r["threads"] for r in subset], [r["t_par"] for r in subset], marker="o", label=method)
seq = next(r["t_seq"] for r in rows if r["N"] == n)
ax.axhline(seq, linestyle="--", label="Sequential baseline")
ax.set(title=f"Execution time comparison (N={n})", xlabel="OpenMP threads", ylabel="Median execution time (seconds)")
ax.set_xticks(threads); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout()
fig.savefig(OUT / "execution_time_comparison.png", dpi=160); plt.close(fig)
print(f"Created charts in {OUT}")
