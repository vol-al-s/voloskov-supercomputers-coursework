
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path("/opt/parallel-lab")
INPUT = BASE / "results/benchmarks/benchmark_results.csv"
OUTPUT = BASE / "results/plots"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(INPUT, encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise RuntimeError("Benchmark table is empty")

names = {
    "Sequential": "Sequential",
    "OpenMP_1": "OpenMP (1)",
    "OpenMP_2": "OpenMP (2)",
    "MPI_1": "MPI (1 process)",
    "MPI_2": "MPI (2 processes)",
    "MPI_2_nodes": "MPI (2 nodes)",
    "MPI_4": "MPI (4 processes)",
    "Hybrid_2x1": "Hybrid (2x1)",
    "Hybrid_2x2": "Hybrid (2x2)",
}

rows.sort(key=lambda r: [
    "Sequential", "OpenMP_1", "OpenMP_2",
    "MPI_1", "MPI_2", "MPI_2_nodes",
    "MPI_4", "Hybrid_2x1", "Hybrid_2x2"
].index(r["experiment"]))

labels = [names[r["experiment"]] for r in rows]

times = [float(r["time_seconds"]) for r in rows]
speedups = [float(r["speedup"]) for r in rows]
efficiencies = [
    float(r["efficiency_percent"]) for r in rows
]


def create_bar_chart(
    values,
    ylabel,
    title,
    filename,
    reference=None
):
    fig, ax = plt.subplots(figsize=(13, 6))

    bars = ax.bar(labels, values)

    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=15, pad=15)
    ax.grid(axis="y", alpha=0.25)

    if reference is not None:
        ax.axhline(
            reference,
            linestyle="--",
            label=f"Reference = {reference}",
        )
        ax.legend()

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

    ax.tick_params(axis="x", rotation=25)
    ax.margins(y=0.15)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=220)
    plt.close(fig)


create_bar_chart(
    times,
    "Execution time (seconds)",
    "Comparison of execution time",
    "execution_time.png"
)

create_bar_chart(
    speedups,
    "Speedup",
    "Parallel speedup relative to Sequential",
    "speedup.png",
    reference=1.0
)

create_bar_chart(
    efficiencies,
    "Efficiency (%)",
    "Parallel efficiency",
    "efficiency.png",
    reference=100.0
)

print("GRAPHS CREATED:")
for name in [
    "execution_time.png",
    "speedup.png",
    "efficiency.png"
]:
    print(OUTPUT / name)

print("\nBEST CONFIGURATION:")
best = min(rows, key=lambda r: float(r["time_seconds"]))
print(names[best["experiment"]])
print("Time:", best["time_seconds"], "seconds")
print("Speedup:", best["speedup"])
print("Efficiency:", best["efficiency_percent"], "%")
