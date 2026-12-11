#!/usr/bin/env python3
"""Aggregate the three-way look-back weight experiment."""

import csv
import glob
import math
import os
import statistics
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_DIR = os.path.join(ROOT, "results_teacher_revision", "runs")
BATCH_ROOT = os.path.join(ROOT, "results_teacher_revision", "lookback_weight", "console_logs")
OUT_ROOT = os.path.join(ROOT, "results_teacher_revision", "lookback_weight", "analysis")
WARMUP_S = 8.0

METHODS = ("lb_uniform_low", "lb_event_conditioned", "lb_uniform_high")
LABELS = {
    "lb_uniform_low": "Uniform low (0.25/0.25)",
    "lb_event_conditioned": "Event-conditioned (0.25/2.0)",
    "lb_uniform_high": "Uniform high (2.0/2.0)",
}


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantile(values, q):
    values = sorted(values)
    pos = q * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def rms(values):
    return math.sqrt(statistics.fmean(v * v for v in values))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def latest_batch():
    manifests = glob.glob(os.path.join(BATCH_ROOT, "*", "manifest.csv"))
    if not manifests:
        raise FileNotFoundError("No look-back weight manifest found")
    return os.path.dirname(max(manifests, key=os.path.getmtime))


def one_match(pattern):
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def internal_metrics(run_id, start_ros):
    matches = glob.glob(os.path.join(RUN_DIR, "internal", f"*{run_id}*.csv"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one internal log for {run_id}, found {len(matches)}")
    rows = [r for r in read_csv(matches[0]) if float(r["ros_time"]) >= start_ros]
    solve = [float(r["solve_ms"]) for r in rows]
    miss = [float(r["deadline_miss"]) for r in rows]
    return quantile(solve, 0.95), statistics.fmean(miss)


def run_metrics(manifest_row):
    method = manifest_row["method"]
    run_id = manifest_row["run_id"]
    path = one_match(os.path.join(RUN_DIR, f"{method}_{run_id}_common.csv"))
    rows = [r for r in read_csv(path) if float(r["elapsed_time"]) >= WARMUP_S]
    if len(rows) < 2:
        raise RuntimeError(f"Incomplete run: {path}")
    lb = [r for r in rows if int(float(r["lookback_indicator"])) == 1]
    non_lb = [r for r in rows if int(float(r["lookback_indicator"])) == 0]

    def mean(source, key):
        return statistics.fmean(float(r[key]) for r in source)

    omega = [float(r["camera_omega"]) for r in rows]
    pan = [float(r["camera_pan"]) for r in rows]
    total_variation = sum(abs(wrap(b - a)) for a, b in zip(pan, pan[1:]))
    new_cells = (
        float(rows[-1]["new_known_cells_total"])
        - float(rows[0]["new_known_cells_total"])
    )
    resolution = float(rows[-1]["map_resolution"])
    solve_p95, deadline_miss = internal_metrics(run_id, float(rows[0]["ros_time"]))

    return {
        "replicate": int(manifest_row["replicate"]),
        "method": method,
        "lambda_lock": float(manifest_row["lambda_lock"]),
        "lambda_lock_lookback": float(manifest_row["lambda_lock_lookback"]),
        "samples_after_warmup": len(rows),
        "lookback_samples": len(lb),
        "lookback_fixation_ratio": mean(lb, "fixation_indicator"),
        "lookback_mean_error_deg": math.degrees(mean(lb, "angular_error")),
        "lookback_fov_violation_ratio": mean(lb, "fov_violation"),
        "nonlookback_fixation_ratio": mean(non_lb, "fixation_indicator"),
        "nonlookback_mean_error_deg": math.degrees(mean(non_lb, "angular_error")),
        "nonlookback_mean_margin_deg": math.degrees(mean(non_lb, "angular_margin_rad")),
        "nonlookback_fov_violation_ratio": mean(non_lb, "fov_violation"),
        "overall_fov_violation_ratio": mean(rows, "fov_violation"),
        "new_area_m2": new_cells * resolution * resolution,
        "camera_rate_rms_rad_s": rms(omega),
        "camera_total_variation_rad": total_variation,
        "solve_p95_ms": solve_p95,
        "deadline_miss_ratio": deadline_miss,
        "source_csv": path,
    }


def mean_std(rows, key):
    values = [float(r[key]) for r in rows]
    return statistics.fmean(values), statistics.stdev(values)


def fmt(pair, scale=1.0, digits=2):
    mean, std = pair
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def paired(per_run, baseline, treatment, label):
    left = {r["replicate"]: r for r in per_run if r["method"] == baseline}
    right = {r["replicate"]: r for r in per_run if r["method"] == treatment}
    output = []
    for rep in sorted(left):
        a, b = left[rep], right[rep]
        output.append({
            "comparison": label,
            "replicate": rep,
            "lookback_fixation_difference_percentage_points": 100.0 * (
                b["lookback_fixation_ratio"] - a["lookback_fixation_ratio"]
            ),
            "lookback_mean_error_difference_deg": (
                b["lookback_mean_error_deg"] - a["lookback_mean_error_deg"]
            ),
            "nonlookback_margin_difference_deg": (
                b["nonlookback_mean_margin_deg"] - a["nonlookback_mean_margin_deg"]
            ),
            "new_area_difference_m2": b["new_area_m2"] - a["new_area_m2"],
            "fov_difference_percentage_points": 100.0 * (
                b["overall_fov_violation_ratio"] - a["overall_fov_violation_ratio"]
            ),
            "rate_rms_difference_rad_s": (
                b["camera_rate_rms_rad_s"] - a["camera_rate_rms_rad_s"]
            ),
        })
    return output


def main():
    batch_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else latest_batch()
    manifest = read_csv(os.path.join(batch_dir, "manifest.csv"))
    if len(manifest) != 9:
        raise RuntimeError(f"Expected 9 runs, found {len(manifest)}")
    per_run = [run_metrics(row) for row in manifest]

    batch_id = os.path.basename(batch_dir)
    out_dir = os.path.join(OUT_ROOT, batch_id)
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "per_run_metrics.csv"), per_run)
    grouped = {m: [r for r in per_run if r["method"] == m] for m in METHODS}

    keys = (
        "lookback_fixation_ratio", "lookback_mean_error_deg",
        "nonlookback_fixation_ratio", "nonlookback_mean_error_deg",
        "nonlookback_mean_margin_deg", "overall_fov_violation_ratio",
        "new_area_m2", "camera_rate_rms_rad_s", "camera_total_variation_rad",
        "solve_p95_ms", "deadline_miss_ratio",
    )
    summary = []
    for method in METHODS:
        row = {"method": method, "label": LABELS[method]}
        for key in keys:
            mean, std = mean_std(grouped[method], key)
            row[key + "_mean"] = mean
            row[key + "_std"] = std
        summary.append(row)
    write_csv(os.path.join(out_dir, "summary_mean_std.csv"), summary)

    paired_rows = []
    paired_rows += paired(per_run, "lb_uniform_low", "lb_event_conditioned", "event_minus_low")
    paired_rows += paired(per_run, "lb_uniform_high", "lb_event_conditioned", "event_minus_high")
    write_csv(os.path.join(out_dir, "paired_effects.csv"), paired_rows)

    with open(os.path.join(out_dir, "table_lookback_weight.md"), "w") as stream:
        stream.write("# Look-back weight timing ablation\n\n")
        stream.write(f"Batch: `{batch_id}`; n=3; metrics start after {WARMUP_S:.0f}-s initialization.\n\n")
        stream.write("| Configuration | LB-fix. (%) ↓ | LB error (°) ↑ | Non-LB margin (°) ↑ | FOV viol. (%) ↓ | New area (m²) ↑ | Rate RMS (rad/s) ↓ |\n")
        stream.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for method in METHODS:
            rows = grouped[method]
            stream.write(
                f"| {LABELS[method]} | "
                f"{fmt(mean_std(rows, 'lookback_fixation_ratio'), 100)} | "
                f"{fmt(mean_std(rows, 'lookback_mean_error_deg'))} | "
                f"{fmt(mean_std(rows, 'nonlookback_mean_margin_deg'))} | "
                f"{fmt(mean_std(rows, 'overall_fov_violation_ratio'), 100, 3)} | "
                f"{fmt(mean_std(rows, 'new_area_m2'))} | "
                f"{fmt(mean_std(rows, 'camera_rate_rms_rad_s'), digits=3)} |\n"
            )
    print(out_dir)


if __name__ == "__main__":
    main()
