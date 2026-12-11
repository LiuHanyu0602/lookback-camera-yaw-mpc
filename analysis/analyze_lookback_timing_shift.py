#!/usr/bin/env python3
"""Analyze aligned versus phase-shifted fixation-weight timing."""

import csv
import glob
import math
import os
import statistics
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_DIR = os.path.join(ROOT, "results_teacher_revision", "runs")
BATCH_ROOT = os.path.join(
    ROOT, "results_teacher_revision", "lookback_timing_shift", "forward", "console_logs"
)
WARMUP_S = 8.0
METHODS = ("timing_aligned", "timing_shifted_nonlookback")


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latest_batch():
    manifests = glob.glob(os.path.join(BATCH_ROOT, "*", "manifest.csv"))
    if not manifests:
        raise FileNotFoundError("No timing-shift manifest found")
    return os.path.dirname(max(manifests, key=os.path.getmtime))


def one_match(pattern):
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rms(values):
    return math.sqrt(statistics.fmean(value * value for value in values))


def binary_episode_metrics(flags, durations):
    """Return sample count, total time, episode count, and longest duration."""
    sample_count = sum(int(bool(flag)) for flag in flags)
    total_time = 0.0
    episode_count = 0
    longest_time = 0.0
    current_time = 0.0
    active = False
    for flag, duration in zip(flags, durations):
        if flag:
            if not active:
                episode_count += 1
                active = True
            current_time += duration
            total_time += duration
            longest_time = max(longest_time, current_time)
        else:
            active = False
            current_time = 0.0
    return sample_count, total_time, episode_count, longest_time


def row_durations(rows, time_key):
    times = [float(row[time_key]) for row in rows]
    diffs = [b - a for a, b in zip(times, times[1:]) if 0.0 < b - a < 1.0]
    fallback = statistics.median(diffs)
    return [max(0.0, min(1.0, b - a)) for a, b in zip(times, times[1:])] + [fallback]


def window_metrics(internal_path, start_ros):
    rows = [row for row in read_csv(internal_path) if float(row["ros_time"]) >= start_ros]
    dt = row_durations(rows, "ros_time")
    high = [int(float(row["high_weight_indicator"])) for row in rows]
    lookback = [int(float(row["lookback_indicator"])) for row in rows]
    rises = sum(curr == 1 and prev == 0 for prev, curr in zip(high, high[1:]))
    high_time = sum(delta * flag for delta, flag in zip(dt, high))
    overlap_time = sum(delta * h * lb for delta, h, lb in zip(dt, high, lookback))
    return rises, high_time, overlap_time


def run_metrics(manifest_row):
    method = manifest_row["method"]
    run_id = manifest_row["run_id"]
    common_path = one_match(os.path.join(RUN_DIR, f"{method}_{run_id}_common.csv"))
    internal_path = one_match(os.path.join(RUN_DIR, "internal", f"*{run_id}*.csv"))
    rows = [row for row in read_csv(common_path) if float(row["elapsed_time"]) >= WARMUP_S]
    if len(rows) < 2:
        raise RuntimeError(f"Incomplete run: {common_path}")
    dt = row_durations(rows, "elapsed_time")
    lb = [int(float(row["lookback_indicator"])) for row in rows]
    fixation = [int(float(row["fixation_indicator"])) for row in rows]
    fov = [float(row["fov_violation"]) for row in rows]
    error = [math.degrees(float(row["angular_error"])) for row in rows]
    omega = [float(row["camera_omega"]) for row in rows]
    pan = [float(row["camera_pan"]) for row in rows]
    lb_time = sum(delta * flag for delta, flag in zip(dt, lb))
    lb_fix_time = sum(delta * a * b for delta, a, b in zip(dt, lb, fixation))
    lb_errors = [value for value, flag in zip(error, lb) if flag]
    non_lb_errors = [value for value, flag in zip(error, lb) if not flag]
    lb_mean_error = statistics.fmean(lb_errors)
    non_lb_mean_error = statistics.fmean(non_lb_errors)
    new_cells = float(rows[-1]["new_known_cells_total"]) - float(rows[0]["new_known_cells_total"])
    resolution = float(rows[-1]["map_resolution"])
    total_rotation = sum(abs(wrap(b - a)) for a, b in zip(pan, pan[1:]))
    (
        fov_sample_count,
        fov_total_time,
        fov_episode_count,
        fov_longest_time,
    ) = binary_episode_metrics(fov, dt)
    switches, high_time, overlap_time = window_metrics(internal_path, float(rows[0]["ros_time"]))
    return {
        "replicate": int(manifest_row["replicate"]),
        "method": method,
        "weight_phase_offset_s": float(manifest_row["weight_phase_offset"]),
        "samples_after_warmup": len(rows),
        "lookback_time_s": lb_time,
        "lookback_fixation_time_s": lb_fix_time,
        "lookback_fixation_ratio": lb_fix_time / lb_time if lb_time else float("nan"),
        "lookback_mean_error_deg": lb_mean_error,
        "non_lookback_mean_error_deg": non_lb_mean_error,
        "lookback_selectivity_deg": lb_mean_error - non_lb_mean_error,
        "fov_violation_ratio": statistics.fmean(fov),
        "fov_violation_samples": fov_sample_count,
        "fov_violation_time_s": fov_total_time,
        "fov_violation_episode_count": fov_episode_count,
        "fov_longest_continuous_s": fov_longest_time,
        "new_area_m2": new_cells * resolution * resolution,
        "camera_rate_rms_rad_s": rms(omega),
        "camera_total_rotation_rad": total_rotation,
        "high_weight_switch_count": switches,
        "high_weight_time_s": high_time,
        "high_weight_lookback_overlap_s": overlap_time,
        "common_csv": common_path,
        "internal_csv": internal_path,
    }


def mean_std(rows, key):
    values = [float(row[key]) for row in rows]
    return statistics.fmean(values), statistics.stdev(values)


def fmt(pair, scale=1.0, digits=2):
    return f"{pair[0] * scale:.{digits}f} ± {pair[1] * scale:.{digits}f}"


def main():
    batch_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else latest_batch()
    manifest = read_csv(os.path.join(batch_dir, "manifest.csv"))
    if len(manifest) != 6:
        raise RuntimeError(f"Expected six runs, found {len(manifest)}")
    per_run = [run_metrics(row) for row in manifest]
    grouped = {method: [row for row in per_run if row["method"] == method] for method in METHODS}
    if any(len(rows) != 3 for rows in grouped.values()):
        raise RuntimeError("Expected three completed runs per method")

    if f"{os.sep}complex_route_c{os.sep}" in batch_dir:
        route = "complex_route_c"
        out_dir = os.path.join(
            ROOT, "results_teacher_revision", "complex_route_c",
            "timing", "analysis", os.path.basename(batch_dir)
        )
    else:
        route = "reverse" if f"{os.sep}reverse{os.sep}" in batch_dir else "forward"
        out_dir = os.path.join(
            ROOT, "results_teacher_revision", "lookback_timing_shift",
            route, "analysis", os.path.basename(batch_dir)
        )
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "per_run_metrics.csv"), per_run)
    keys = (
        "lookback_time_s", "lookback_fixation_time_s", "lookback_fixation_ratio",
        "lookback_mean_error_deg", "non_lookback_mean_error_deg",
        "lookback_selectivity_deg", "fov_violation_ratio", "new_area_m2",
        "fov_violation_samples", "fov_violation_time_s",
        "fov_violation_episode_count", "fov_longest_continuous_s",
        "camera_rate_rms_rad_s", "camera_total_rotation_rad",
        "high_weight_switch_count", "high_weight_time_s",
        "high_weight_lookback_overlap_s",
    )
    summary = []
    for method in METHODS:
        item = {"method": method}
        for key in keys:
            mean, std = mean_std(grouped[method], key)
            item[key + "_mean"] = mean
            item[key + "_std"] = std
        summary.append(item)
    write_csv(os.path.join(out_dir, "summary_mean_std.csv"), summary)

    paired = []
    aligned = {row["replicate"]: row for row in grouped["timing_aligned"]}
    shifted = {row["replicate"]: row for row in grouped["timing_shifted_nonlookback"]}
    for rep in sorted(aligned):
        a, b = aligned[rep], shifted[rep]
        paired.append({
            "replicate": rep,
            "aligned_minus_shifted_lb_fixation_time_s": a["lookback_fixation_time_s"] - b["lookback_fixation_time_s"],
            "aligned_minus_shifted_lb_fixation_percentage_points": 100.0 * (a["lookback_fixation_ratio"] - b["lookback_fixation_ratio"]),
            "aligned_minus_shifted_lb_error_deg": a["lookback_mean_error_deg"] - b["lookback_mean_error_deg"],
            "aligned_minus_shifted_non_lb_error_deg": a["non_lookback_mean_error_deg"] - b["non_lookback_mean_error_deg"],
            "aligned_minus_shifted_selectivity_deg": a["lookback_selectivity_deg"] - b["lookback_selectivity_deg"],
            "aligned_minus_shifted_fov_percentage_points": 100.0 * (a["fov_violation_ratio"] - b["fov_violation_ratio"]),
            "aligned_minus_shifted_fov_longest_continuous_s": a["fov_longest_continuous_s"] - b["fov_longest_continuous_s"],
            "aligned_minus_shifted_new_area_m2": a["new_area_m2"] - b["new_area_m2"],
            "aligned_minus_shifted_total_rotation_rad": a["camera_total_rotation_rad"] - b["camera_total_rotation_rad"],
        })
    write_csv(os.path.join(out_dir, "paired_effects.csv"), paired)

    with open(os.path.join(out_dir, "table_timing_shift.md"), "w") as stream:
        stream.write(f"# {route} fixation-weight timing control\n\n")
        stream.write("| Timing | LB fixation time (s) ↓ | LB fixation (%) ↓ | LB error (°) ↑ | Non-LB error (°) ↓ | LB selectivity (°) ↑ | Target outside FOV (%) ↓ | New area (m²) ↑ | Rate RMS (rad/s) ↓ | Total rotation (rad) ↓ |\n")
        stream.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for method in METHODS:
            rows = grouped[method]
            stream.write(
                f"| {method} | {fmt(mean_std(rows, 'lookback_fixation_time_s'))} | "
                f"{fmt(mean_std(rows, 'lookback_fixation_ratio'), 100)} | "
                f"{fmt(mean_std(rows, 'lookback_mean_error_deg'))} | "
                f"{fmt(mean_std(rows, 'non_lookback_mean_error_deg'))} | "
                f"{fmt(mean_std(rows, 'lookback_selectivity_deg'))} | "
                f"{fmt(mean_std(rows, 'fov_violation_ratio'), 100, 3)} | "
                f"{fmt(mean_std(rows, 'new_area_m2'))} | "
                f"{fmt(mean_std(rows, 'camera_rate_rms_rad_s'), digits=3)} | "
                f"{fmt(mean_std(rows, 'camera_total_rotation_rad'))} |\n"
            )
        stream.write("\n## Schedule verification\n\n")
        stream.write("| Timing | High-weight switches | High-weight time (s) | Overlap with true look-back (s) |\n")
        stream.write("|---|---:|---:|---:|\n")
        for method in METHODS:
            rows = grouped[method]
            stream.write(
                f"| {method} | {fmt(mean_std(rows, 'high_weight_switch_count'))} | "
                f"{fmt(mean_std(rows, 'high_weight_time_s'))} | "
                f"{fmt(mean_std(rows, 'high_weight_lookback_overlap_s'))} |\n"
            )
        stream.write("\n## FOV violation episodes\n\n")
        stream.write("| Timing | Violating samples | Total violation time (s) | Episodes | Longest continuous violation (s) |\n")
        stream.write("|---|---:|---:|---:|---:|\n")
        for method in METHODS:
            rows = grouped[method]
            stream.write(
                f"| {method} | {fmt(mean_std(rows, 'fov_violation_samples'))} | "
                f"{fmt(mean_std(rows, 'fov_violation_time_s'), digits=3)} | "
                f"{fmt(mean_std(rows, 'fov_violation_episode_count'))} | "
                f"{fmt(mean_std(rows, 'fov_longest_continuous_s'), digits=3)} |\n"
            )
    print(out_dir)


if __name__ == "__main__":
    main()
