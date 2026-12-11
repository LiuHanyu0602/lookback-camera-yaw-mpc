#!/usr/bin/env python3
"""Audit Route C timing controls on shared complete 8-s cycles.

All six Route C timing runs cover ROS time [11, 411), which comprises 50
complete periods for the configured 8-s schedule with phase 3 s.  Cropping to
this common interval removes the endpoint-dependent difference in high-weight
exposure noted in the full-run analysis.
"""

import csv
import glob
import math
import os
import statistics


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_DIR = os.path.join(ROOT, "results_teacher_revision", "runs")
OUT_DIR = os.path.join(
    ROOT,
    "results_teacher_revision",
    "complex_route_c",
    "timing",
    "common_complete_cycles",
)
START_ROS = 11.0
END_ROS = 411.0
PERIOD_S = 8.0
METHODS = ("timing_aligned", "timing_shifted_nonlookback")


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def one(pattern):
    paths = glob.glob(pattern)
    if len(paths) != 1:
        raise RuntimeError(f"Expected one path for {pattern}, found {len(paths)}")
    return paths[0]


def dt_with_bounds(rows, key, start, end):
    times = [float(row[key]) for row in rows]
    valid = [b - a for a, b in zip(times, times[1:]) if 0.0 < b - a < 1.0]
    fallback = statistics.median(valid)
    boundaries = times[1:] + [min(end, times[-1] + fallback)]
    return [max(0.0, min(end, b) - max(start, a)) for a, b in zip(times, boundaries)]


def mean_std(rows, key):
    values = [float(row[key]) for row in rows]
    return statistics.fmean(values), statistics.stdev(values)


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if abs((END_ROS - START_ROS) / PERIOD_S - 50.0) > 1e-12:
        raise RuntimeError("Audit interval is not 50 complete periods")

    output = []
    for replicate in (1, 2, 3):
        for method in METHODS:
            run_id = f"{method}_route_c_{method}_r{replicate}_20261125_210826"
            common_path = one(os.path.join(RUN_DIR, run_id + "_common.csv"))
            internal_path = one(
                os.path.join(RUN_DIR, "internal", run_id + "_*.csv")
            )
            common_all = read_csv(common_path)
            internal_all = read_csv(internal_path)
            if float(common_all[0]["ros_time"]) > START_ROS or float(common_all[-1]["ros_time"]) < END_ROS:
                raise RuntimeError(f"Common log does not cover audit interval: {common_path}")
            if float(internal_all[0]["ros_time"]) > START_ROS or float(internal_all[-1]["ros_time"]) < END_ROS:
                raise RuntimeError(f"Internal log does not cover audit interval: {internal_path}")

            common = [
                row for row in common_all
                if START_ROS <= float(row["ros_time"]) < END_ROS
            ]
            internal = [
                row for row in internal_all
                if START_ROS <= float(row["ros_time"]) < END_ROS
            ]
            dt_common = dt_with_bounds(common, "ros_time", START_ROS, END_ROS)
            dt_internal = dt_with_bounds(internal, "ros_time", START_ROS, END_ROS)
            lb = [int(float(row["lookback_indicator"])) for row in common]
            errors = [math.degrees(float(row["angular_error"])) for row in common]
            lb_errors = [value for value, flag in zip(errors, lb) if flag]
            non_lb_errors = [value for value, flag in zip(errors, lb) if not flag]
            fixation = [int(float(row["fixation_indicator"])) for row in common]
            fov = [int(float(row["fov_violation"])) for row in common]
            high = [int(float(row["high_weight_indicator"])) for row in internal]
            high_time = sum(delta * flag for delta, flag in zip(dt_internal, high))
            lookback_time = sum(delta * flag for delta, flag in zip(dt_common, lb))
            lb_fixation_time = sum(
                delta * lookback * fixed
                for delta, lookback, fixed in zip(dt_common, lb, fixation)
            )
            fov_time = sum(delta * flag for delta, flag in zip(dt_common, fov))
            output.append({
                "replicate": replicate,
                "method": method,
                "start_ros_s": START_ROS,
                "end_ros_s": END_ROS,
                "complete_periods": 50,
                "high_weight_time_s": high_time,
                "lookback_time_s": lookback_time,
                "lookback_fixation_time_s": lb_fixation_time,
                "lookback_mean_error_deg": statistics.fmean(lb_errors),
                "non_lookback_mean_error_deg": statistics.fmean(non_lb_errors),
                "lookback_selectivity_deg": statistics.fmean(lb_errors) - statistics.fmean(non_lb_errors),
                "angular_fov_violation_ratio": statistics.fmean(fov),
                "angular_fov_violation_time_s": fov_time,
                "common_samples": len(common),
                "internal_samples": len(internal),
                "common_csv": common_path,
                "internal_csv": internal_path,
            })

    os.makedirs(OUT_DIR, exist_ok=True)
    write_csv(os.path.join(OUT_DIR, "per_run_metrics.csv"), output)

    grouped = {
        method: [row for row in output if row["method"] == method]
        for method in METHODS
    }
    metrics = (
        "high_weight_time_s",
        "lookback_fixation_time_s",
        "lookback_mean_error_deg",
        "non_lookback_mean_error_deg",
        "lookback_selectivity_deg",
        "angular_fov_violation_ratio",
        "angular_fov_violation_time_s",
    )
    summary = []
    for method in METHODS:
        row = {"method": method, "n": 3, "complete_periods": 50}
        for metric in metrics:
            mean, std = mean_std(grouped[method], metric)
            row[metric + "_mean"] = mean
            row[metric + "_std"] = std
        summary.append(row)
    write_csv(os.path.join(OUT_DIR, "summary_mean_std.csv"), summary)

    aligned = {row["replicate"]: row for row in grouped["timing_aligned"]}
    shifted = {
        row["replicate"]: row
        for row in grouped["timing_shifted_nonlookback"]
    }
    paired = []
    for replicate in (1, 2, 3):
        a, s = aligned[replicate], shifted[replicate]
        paired.append({
            "replicate": replicate,
            "aligned_minus_shifted_high_weight_time_s": a["high_weight_time_s"] - s["high_weight_time_s"],
            "aligned_minus_shifted_lookback_error_deg": a["lookback_mean_error_deg"] - s["lookback_mean_error_deg"],
            "aligned_minus_shifted_non_lookback_error_deg": a["non_lookback_mean_error_deg"] - s["non_lookback_mean_error_deg"],
            "aligned_minus_shifted_selectivity_deg": a["lookback_selectivity_deg"] - s["lookback_selectivity_deg"],
        })
    write_csv(os.path.join(OUT_DIR, "paired_effects.csv"), paired)

    with open(os.path.join(OUT_DIR, "audit_summary.md"), "w") as stream:
        stream.write("# Route C common complete-cycle audit\n\n")
        stream.write(
            "All six logs are restricted to ROS time [11, 411), exactly 50 "
            "complete 8-s periods shared by both timing controls.\n\n"
        )
        stream.write("| Timing | High-weight time (s) | LB error (deg) | Non-LB error (deg) | Selectivity (deg) | Angular FOV violation (%) |\n")
        stream.write("|---|---:|---:|---:|---:|---:|\n")
        for row in summary:
            label = "Aligned" if row["method"] == "timing_aligned" else "Shifted"
            def f(metric, scale=1.0, digits=2):
                return f"{row[metric + '_mean'] * scale:.{digits}f} +/- {row[metric + '_std'] * scale:.{digits}f}"
            stream.write(
                f"| {label} | {f('high_weight_time_s')} | "
                f"{f('lookback_mean_error_deg')} | "
                f"{f('non_lookback_mean_error_deg')} | "
                f"{f('lookback_selectivity_deg')} | "
                f"{f('angular_fov_violation_ratio', 100.0, 3)} |\n"
            )
        stream.write("\nPaired aligned-minus-shifted changes:\n\n")
        for row in paired:
            stream.write(
                f"- Run {row['replicate']}: high-weight time "
                f"{row['aligned_minus_shifted_high_weight_time_s']:+.3f} s; "
                f"LB error {row['aligned_minus_shifted_lookback_error_deg']:+.3f} deg; "
                f"non-LB error {row['aligned_minus_shifted_non_lookback_error_deg']:+.3f} deg; "
                f"selectivity {row['aligned_minus_shifted_selectivity_deg']:+.3f} deg.\n"
            )

    print(OUT_DIR)


if __name__ == "__main__":
    main()
