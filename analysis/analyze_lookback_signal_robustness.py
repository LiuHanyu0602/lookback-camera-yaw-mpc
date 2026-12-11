#!/usr/bin/env python3
"""Analyze delayed and event-missed look-back signals against saved controls."""

import csv
import math
import os
import statistics
import sys

from analyze_lookback_timing_shift import (
    read_csv,
    row_durations,
    run_metrics,
    write_csv,
)


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REFERENCE_FILES = {
    "complex_c": os.path.join(
        ROOT,
        "results_teacher_revision/complex_route_c/timing/analysis/20261125_210826/per_run_metrics.csv",
    ),
    "reverse": os.path.join(
        ROOT,
        "results_teacher_revision/lookback_timing_shift/reverse/analysis/20261124_143742/per_run_metrics.csv",
    ),
}
REFERENCE_METHODS = {
    "timing_aligned": "ideal",
    "timing_shifted_nonlookback": "shifted_reference",
}
WARMUP_S = 8.0
METRICS = (
    "lookback_fixation_time_s",
    "lookback_mean_error_deg",
    "non_lookback_mean_error_deg",
    "lookback_selectivity_deg",
    "fov_violation_ratio",
    "new_area_m2",
    "camera_rate_rms_rad_s",
    "camera_total_rotation_rad",
    "signal_sample_recall",
    "signal_sample_precision",
    "true_event_count",
    "perceived_event_count",
)


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def count_rises(flags):
    if not flags:
        return 0
    return int(bool(flags[0])) + sum(
        curr == 1 and prev == 0 for prev, curr in zip(flags, flags[1:])
    )


def signal_metrics(internal_path, start_ros):
    rows = [
        row for row in read_csv(internal_path)
        if float(row["ros_time"]) >= start_ros
    ]
    if not rows or "perceived_lookback_indicator" not in rows[0]:
        return {
            "signal_sample_recall": float("nan"),
            "signal_sample_precision": float("nan"),
            "true_event_count": float("nan"),
            "perceived_event_count": float("nan"),
        }
    dt = row_durations(rows, "ros_time")
    truth = [int(float(row["lookback_indicator"])) for row in rows]
    perceived = [
        int(float(row["perceived_lookback_indicator"])) for row in rows
    ]
    true_time = sum(delta * flag for delta, flag in zip(dt, truth))
    perceived_time = sum(delta * flag for delta, flag in zip(dt, perceived))
    overlap = sum(
        delta * a * b for delta, a, b in zip(dt, truth, perceived)
    )
    return {
        "signal_sample_recall": safe_div(overlap, true_time),
        "signal_sample_precision": safe_div(overlap, perceived_time),
        "true_event_count": count_rises(truth),
        "perceived_event_count": count_rises(perceived),
    }


def mean_std(rows, key):
    values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def fmt(mean, std, scale=1.0, digits=2):
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def reference_rows():
    output = []
    for route, path in REFERENCE_FILES.items():
        for row in read_csv(path):
            if row["method"] not in REFERENCE_METHODS:
                continue
            item = dict(row)
            item["route"] = route
            item["method"] = REFERENCE_METHODS[row["method"]]
            item["lookback_signal_delay_s"] = (
                0.0 if item["method"] == "ideal" else 4.0
            )
            item["lookback_event_miss_rate"] = 0.0
            item["lookback_event_seed"] = -1
            item["signal_sample_recall"] = (
                1.0 if item["method"] == "ideal" else 0.0
            )
            item["signal_sample_precision"] = (
                1.0 if item["method"] == "ideal" else 0.0
            )
            item["true_event_count"] = float("nan")
            item["perceived_event_count"] = float("nan")
            output.append(item)
    return output


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: analyze_lookback_signal_robustness.py BATCH_CONSOLE_DIR"
        )
    batch_dir = os.path.abspath(sys.argv[1])
    manifest = read_csv(os.path.join(batch_dir, "manifest.csv"))
    if len(manifest) != 15:
        raise RuntimeError(f"Expected 15 new runs, found {len(manifest)}")

    new_rows = []
    for manifest_row in manifest:
        base = run_metrics(manifest_row)
        base.update(
            {
                "route": manifest_row["route"],
                "lookback_signal_delay_s": float(
                    manifest_row["lookback_signal_delay_s"]
                ),
                "lookback_event_miss_rate": float(
                    manifest_row["lookback_event_miss_rate"]
                ),
                "lookback_event_seed": int(manifest_row["lookback_event_seed"]),
            }
        )
        start_ros = min(
            float(row["ros_time"])
            for row in read_csv(base["common_csv"])
            if float(row["elapsed_time"]) >= WARMUP_S
        )
        base.update(signal_metrics(base["internal_csv"], start_ros))
        new_rows.append(base)

    combined = reference_rows() + new_rows
    out_dir = os.path.join(
        ROOT,
        "results_teacher_revision/lookback_signal_robustness/analysis",
        os.path.basename(batch_dir),
    )
    os.makedirs(out_dir, exist_ok=True)

    fields = [
        "route", "replicate", "method", "lookback_signal_delay_s",
        "lookback_event_miss_rate", "lookback_event_seed",
    ] + list(METRICS) + ["common_csv", "internal_csv"]
    normalized = [
        {field: row.get(field, float("nan")) for field in fields}
        for row in combined
    ]
    write_csv(os.path.join(out_dir, "per_run_metrics.csv"), normalized)

    grouped = {}
    for row in normalized:
        grouped.setdefault((row["route"], row["method"]), []).append(row)

    summary = []
    for (route, method), rows in sorted(grouped.items()):
        item = {"route": route, "method": method, "n": len(rows)}
        for metric in METRICS:
            mean, std = mean_std(rows, metric)
            item[metric + "_mean"] = mean
            item[metric + "_std"] = std
        summary.append(item)
    write_csv(os.path.join(out_dir, "summary_mean_std.csv"), summary)

    summary_by_key = {(row["route"], row["method"]): row for row in summary}
    retention = []
    for route in ("complex_c", "reverse"):
        ideal = float(summary_by_key[(route, "ideal")]["lookback_selectivity_deg_mean"])
        shifted = float(
            summary_by_key[(route, "shifted_reference")][
                "lookback_selectivity_deg_mean"
            ]
        )
        denominator = ideal - shifted
        for (row_route, method), row in sorted(summary_by_key.items()):
            if row_route != route or method == "shifted_reference":
                continue
            selectivity = float(row["lookback_selectivity_deg_mean"])
            retention.append(
                {
                    "route": route,
                    "method": method,
                    "selectivity_deg": selectivity,
                    "effect_above_shifted_deg": selectivity - shifted,
                    "effect_retention_percent": (
                        100.0 * (selectivity - shifted) / denominator
                        if abs(denominator) > 1e-12 else float("nan")
                    ),
                }
            )
    write_csv(os.path.join(out_dir, "effect_retention.csv"), retention)

    with open(os.path.join(out_dir, "table_signal_robustness.md"), "w") as stream:
        stream.write("# Look-back signal robustness\n\n")
        stream.write(
            "| Route | Signal condition | Signal recall (%) | LB fixation time (s) | "
            "LB error (°) | Non-LB error (°) | Selectivity (°) | "
            "Effect retained (%) | FOV violation (%) | New area (m²) | "
            "Total rotation (rad) |\n"
        )
        stream.write(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        retention_map = {
            (row["route"], row["method"]): row for row in retention
        }
        method_order = (
            "ideal", "delay_0p5", "delay_1p0", "miss_50",
            "shifted_reference",
        )
        for route in ("complex_c", "reverse"):
            for method in method_order:
                key = (route, method)
                if key not in summary_by_key:
                    continue
                row = summary_by_key[key]
                retained = retention_map.get(key, {}).get(
                    "effect_retention_percent", float("nan")
                )
                retained_text = "reference" if method == "shifted_reference" else f"{retained:.1f}"
                stream.write(
                    f"| {route} | {method} | "
                    f"{fmt(float(row['signal_sample_recall_mean']), float(row['signal_sample_recall_std']), 100.0)} | "
                    f"{fmt(float(row['lookback_fixation_time_s_mean']), float(row['lookback_fixation_time_s_std']))} | "
                    f"{fmt(float(row['lookback_mean_error_deg_mean']), float(row['lookback_mean_error_deg_std']))} | "
                    f"{fmt(float(row['non_lookback_mean_error_deg_mean']), float(row['non_lookback_mean_error_deg_std']))} | "
                    f"{fmt(float(row['lookback_selectivity_deg_mean']), float(row['lookback_selectivity_deg_std']))} | "
                    f"{retained_text} | "
                    f"{fmt(float(row['fov_violation_ratio_mean']), float(row['fov_violation_ratio_std']), 100.0, 3)} | "
                    f"{fmt(float(row['new_area_m2_mean']), float(row['new_area_m2_std']))} | "
                    f"{fmt(float(row['camera_total_rotation_rad_mean']), float(row['camera_total_rotation_rad_std']))} |\n"
                )
    print(out_dir)


if __name__ == "__main__":
    main()
