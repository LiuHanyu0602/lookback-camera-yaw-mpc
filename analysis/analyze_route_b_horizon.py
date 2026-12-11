#!/usr/bin/env python3
"""Aggregate the three-method Route-B horizon experiment.

The analysis is method-independent: visibility, map coverage and physical
camera motion come from common_experiment_evaluator.py. Controller-internal
CSV files are used only for solve-time statistics of the active methods.
"""

import csv
import glob
import math
import os
import statistics
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_DIR = os.path.join(ROOT, "results_teacher_revision", "runs")
BATCH_ROOT = os.path.join(
    ROOT, "results_teacher_revision", "route_b_horizon", "console_logs"
)
OUT_ROOT = os.path.join(ROOT, "results_teacher_revision", "route_b_horizon")
WARMUP_S = 8.0

METHOD_ORDER = ("fixed_offset_045", "one_step_active_n1", "full_mpc_n3")
METHOD_LABELS = {
    "fixed_offset_045": "Fixed-offset (0.45 rad)",
    "one_step_active_n1": "One-step active (N=1)",
    "full_mpc_n3": "Full MPC (N=3)",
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
    return math.sqrt(statistics.fmean(x * x for x in values))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def one_match(pattern):
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def latest_batch():
    manifests = glob.glob(os.path.join(BATCH_ROOT, "*", "manifest.csv"))
    if not manifests:
        raise FileNotFoundError("No Route-B horizon manifest found")
    return os.path.dirname(max(manifests, key=os.path.getmtime))


def internal_metrics(run_id, common_start_ros):
    matches = glob.glob(os.path.join(RUN_DIR, "internal", f"*{run_id}*.csv"))
    if not matches:
        return float("nan"), float("nan")
    rows = read_csv(max(matches, key=os.path.getmtime))
    rows = [r for r in rows if float(r["ros_time"]) >= common_start_ros]
    if not rows or "solve_ms" not in rows[0]:
        return float("nan"), float("nan")
    solve = [float(r["solve_ms"]) for r in rows]
    miss = [float(r["deadline_miss"]) for r in rows]
    return quantile(solve, 0.95), statistics.fmean(miss)


def run_metrics(manifest_row):
    method = manifest_row["method"]
    run_id = manifest_row["run_id"]
    path = one_match(os.path.join(RUN_DIR, f"{method}_{run_id}_common.csv"))
    all_rows = read_csv(path)
    rows = [r for r in all_rows if float(r["elapsed_time"]) >= WARMUP_S]
    if len(rows) < 2:
        raise RuntimeError(f"Incomplete post-warmup data: {path}")

    def vals(key):
        return [float(r[key]) for r in rows]

    margins = [math.degrees(x) for x in vals("angular_margin_rad")]
    omega = vals("camera_omega")
    pan = vals("camera_pan")
    total_variation = sum(abs(wrap(b - a)) for a, b in zip(pan, pan[1:]))
    violation_indices = [i for i, r in enumerate(rows) if int(float(r["fov_violation"]))]
    violation_episodes = []
    if violation_indices:
        start = previous = violation_indices[0]
        for index in violation_indices[1:]:
            if index == previous + 1:
                previous = index
            else:
                violation_episodes.append((start, previous))
                start = previous = index
        violation_episodes.append((start, previous))
    sample_dt = statistics.median(
        float(b["elapsed_time"]) - float(a["elapsed_time"])
        for a, b in zip(rows, rows[1:])
    )
    longest_violation_s = max(
        (
            float(rows[end]["elapsed_time"])
            - float(rows[start]["elapsed_time"])
            + sample_dt
        )
        for start, end in violation_episodes
    ) if violation_episodes else 0.0
    new_cells = (
        float(rows[-1]["new_known_cells_total"])
        - float(rows[0]["new_known_cells_total"])
    )
    resolution = float(rows[-1]["map_resolution"])
    start_ros = float(rows[0]["ros_time"])
    solve_p95, deadline_miss = internal_metrics(run_id, start_ros)

    return {
        "replicate": int(manifest_row["replicate"]),
        "method": method,
        "horizon_steps": int(manifest_row["horizon_steps"]),
        "samples_after_warmup": len(rows),
        "duration_s": float(rows[-1]["elapsed_time"]) - float(rows[0]["elapsed_time"]),
        "fov_violation_ratio": statistics.fmean(vals("fov_violation")),
        "new_area_m2": new_cells * resolution * resolution,
        "mean_margin_deg": statistics.fmean(margins),
        "p05_margin_deg": quantile(margins, 0.05),
        "minimum_margin_deg": min(margins),
        "fov_violation_episode_count": len(violation_episodes),
        "longest_fov_violation_episode_s": longest_violation_s,
        "camera_rate_rms_rad_s": rms(omega),
        "camera_total_variation_rad": total_variation,
        "solve_p95_ms": solve_p95,
        "deadline_miss_ratio": deadline_miss,
        "source_csv": path,
    }


def mean_std(rows, key):
    values = [float(r[key]) for r in rows]
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], float("nan")
    return statistics.fmean(values), statistics.stdev(values)


def fmt(pair, scale=1.0, digits=2):
    mean, std = pair
    if math.isnan(mean):
        return "N/A"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def paired_effects(per_run, baseline, treatment, prefix):
    left = {r["replicate"]: r for r in per_run if r["method"] == baseline}
    right = {r["replicate"]: r for r in per_run if r["method"] == treatment}
    output = []
    for rep in sorted(left):
        a, b = left[rep], right[rep]
        output.append({
            "comparison": prefix,
            "replicate": rep,
            "new_area_difference_m2": b["new_area_m2"] - a["new_area_m2"],
            "new_area_change_percent": 100.0 * (b["new_area_m2"] / a["new_area_m2"] - 1.0),
            "fov_violation_difference_percentage_points": 100.0 * (
                b["fov_violation_ratio"] - a["fov_violation_ratio"]
            ),
            "rate_rms_difference_rad_s": (
                b["camera_rate_rms_rad_s"] - a["camera_rate_rms_rad_s"]
            ),
            "total_variation_difference_rad": (
                b["camera_total_variation_rad"] - a["camera_total_variation_rad"]
            ),
        })
    return output


def main():
    batch_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else latest_batch()
    manifest = read_csv(os.path.join(batch_dir, "manifest.csv"))
    if len(manifest) != 9:
        raise RuntimeError(f"Expected 9 manifest rows, found {len(manifest)}")

    per_run = [run_metrics(row) for row in manifest]
    if len(per_run) != 9:
        raise RuntimeError("Formal comparison requires all nine completed runs")

    batch_id = os.path.basename(batch_dir)
    out_dir = os.path.join(OUT_ROOT, "analysis", batch_id)
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "per_run_metrics.csv"), per_run)

    grouped = {m: [r for r in per_run if r["method"] == m] for m in METHOD_ORDER}
    summary = []
    keys = (
        "fov_violation_ratio", "new_area_m2", "mean_margin_deg", "p05_margin_deg",
        "minimum_margin_deg", "fov_violation_episode_count",
        "longest_fov_violation_episode_s",
        "camera_rate_rms_rad_s", "camera_total_variation_rad", "solve_p95_ms",
        "deadline_miss_ratio",
    )
    for method in METHOD_ORDER:
        row = {"method": method, "label": METHOD_LABELS[method]}
        for key in keys:
            mean, std = mean_std(grouped[method], key)
            row[key + "_mean"] = mean
            row[key + "_std"] = std
        summary.append(row)
    write_csv(os.path.join(out_dir, "summary_mean_std.csv"), summary)

    paired = []
    paired += paired_effects(per_run, "fixed_offset_045", "one_step_active_n1", "N1_minus_fixed")
    paired += paired_effects(per_run, "one_step_active_n1", "full_mpc_n3", "N3_minus_N1")
    paired += paired_effects(per_run, "fixed_offset_045", "full_mpc_n3", "N3_minus_fixed")
    write_csv(os.path.join(out_dir, "paired_effects.csv"), paired)

    with open(os.path.join(out_dir, "table_route_b_horizon.md"), "w") as stream:
        stream.write("# Route-B active-camera and horizon comparison\n\n")
        stream.write(f"Batch: `{batch_id}`; n=3; metrics start after {WARMUP_S:.0f}-s initialization.\n\n")
        stream.write("| Method | FOV viol. (%) ↓ | New area (m²) ↑ | Rate RMS (rad/s) ↓ | Total variation (rad) ↓ | Solve p95 (ms) ↓ | Miss (%) ↓ |\n")
        stream.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for method in METHOD_ORDER:
            rows = grouped[method]
            stream.write(
                f"| {METHOD_LABELS[method]} | "
                f"{fmt(mean_std(rows, 'fov_violation_ratio'), 100, 3)} | "
                f"{fmt(mean_std(rows, 'new_area_m2'))} | "
                f"{fmt(mean_std(rows, 'camera_rate_rms_rad_s'), digits=3)} | "
                f"{fmt(mean_std(rows, 'camera_total_variation_rad'))} | "
                f"{fmt(mean_std(rows, 'solve_p95_ms'))} | "
                f"{fmt(mean_std(rows, 'deadline_miss_ratio'), 100)} |\n"
            )
        stream.write("\nInterpretation must use paired per-replicate effects. Similar map area with "
                     "different motion does not establish a horizon advantage.\n")

    print(out_dir)


if __name__ == "__main__":
    main()
