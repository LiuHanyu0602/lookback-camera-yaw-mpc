#!/usr/bin/env python3
"""Create the paired phase-specific angular-error figure for the manuscript."""

import csv
import os

import matplotlib.pyplot as plt
import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCES = (
    (
        "F",
        os.path.join(
            ROOT,
            "results_teacher_revision/lookback_timing_shift/forward/analysis/20261124_140226/paired_effects.csv",
        ),
    ),
    (
        "R",
        os.path.join(
            ROOT,
            "results_teacher_revision/lookback_timing_shift/reverse/analysis/20261124_143742/paired_effects.csv",
        ),
    ),
    (
        "C",
        os.path.join(
            ROOT,
            "results_teacher_revision/complex_route_c/timing/analysis/20261125_210826/paired_effects.csv",
        ),
    ),
)
OUT_DIR = os.path.join(ROOT, "figures")


def read_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    labels = []
    lookback_deltas = []
    non_lookback_deltas = []
    output_rows = []
    for route_label, path in SOURCES:
        for row in sorted(read_rows(path), key=lambda item: int(item["replicate"])):
            replicate = int(row["replicate"])
            label = f"{route_label}{replicate}"
            lb_delta = float(row["aligned_minus_shifted_lb_error_deg"])
            non_lb_delta = float(row["aligned_minus_shifted_non_lb_error_deg"])
            labels.append(label)
            lookback_deltas.append(lb_delta)
            non_lookback_deltas.append(non_lb_delta)
            output_rows.append(
                {
                    "trial": label,
                    "aligned_minus_shifted_lookback_error_deg": lb_delta,
                    "aligned_minus_shifted_non_lookback_error_deg": non_lb_delta,
                }
            )

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "temporal_angle_differences.csv")
    with open(csv_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    ax.bar(
        x - width / 2,
        lookback_deltas,
        width,
        color="#1f77b4",
        label="Look-back interval",
    )
    ax.bar(
        x + width / 2,
        non_lookback_deltas,
        width,
        color="#e28e2c",
        label="Non-look-back interval",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axvline(2.5, color="#a0a0a0", linewidth=0.8, linestyle="--")
    ax.axvline(5.5, color="#a0a0a0", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Aligned minus shifted mean error (deg)")
    ax.set_xlabel("Paired trial (F: forward, R: reverse, C: complex route)")
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    png_path = os.path.join(OUT_DIR, "temporal_angle_differences.png")
    pdf_path = os.path.join(OUT_DIR, "temporal_angle_differences.pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(csv_path)
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
