#!/usr/bin/env python3
"""Compare event-conditioned and uniform-mid fixation weighting on two routes."""

import csv
import glob
import os
import statistics

from analyze_lookback_weight import run_metrics, write_csv


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results_teacher_revision")
OUT_ROOT = os.path.join(RESULTS, "lookback_midpoint", "analysis")


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def latest_manifest(folder):
    paths = glob.glob(os.path.join(folder, "*", "manifest.csv"))
    if not paths:
        raise FileNotFoundError(f"No manifest under {folder}")
    return max(paths, key=os.path.getmtime)


def mean_std(rows, key):
    values = [float(row[key]) for row in rows]
    return statistics.fmean(values), statistics.stdev(values)


def fmt(pair, scale=1.0, digits=2):
    return f"{pair[0] * scale:.{digits}f} ± {pair[1] * scale:.{digits}f}"


def normalized_row(row, route, configuration):
    result = run_metrics(row)
    result["route"] = route
    result["configuration"] = configuration
    return result


def main():
    midpoint_manifest = latest_manifest(
        os.path.join(RESULTS, "lookback_midpoint", "console_logs")
    )
    route_a_manifest = latest_manifest(
        os.path.join(RESULTS, "lookback_weight", "console_logs")
    )
    route_b_manifest = latest_manifest(
        os.path.join(RESULTS, "route_b_horizon", "console_logs")
    )

    rows = []
    for row in read_csv(midpoint_manifest):
        rows.append(normalized_row(row, row["route"], "uniform_mid_0.7071"))

    for row in read_csv(route_a_manifest):
        if row["method"] == "lb_event_conditioned":
            rows.append(normalized_row(row, "route_a", "event_0.25_2.0"))

    for row in read_csv(route_b_manifest):
        if row["method"] == "full_mpc_n3":
            adapted = dict(row)
            adapted["lambda_lock"] = "0.25"
            rows.append(normalized_row(adapted, "route_b", "event_0.25_2.0"))

    groups = {}
    for row in rows:
        groups.setdefault((row["route"], row["configuration"]), []).append(row)
    if set(len(value) for value in groups.values()) != {3} or len(groups) != 4:
        raise RuntimeError(f"Expected four groups of three runs, got {[(k, len(v)) for k, v in groups.items()]}")

    batch_id = os.path.basename(os.path.dirname(midpoint_manifest))
    out_dir = os.path.join(OUT_ROOT, batch_id)
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "per_run_metrics.csv"), rows)

    keys = (
        "lookback_fixation_ratio", "lookback_mean_error_deg",
        "nonlookback_mean_margin_deg", "overall_fov_violation_ratio",
        "new_area_m2", "camera_rate_rms_rad_s", "camera_total_variation_rad",
        "solve_p95_ms", "deadline_miss_ratio",
    )
    summary = []
    for (route, configuration), group in sorted(groups.items()):
        item = {"route": route, "configuration": configuration}
        for key in keys:
            mean, std = mean_std(group, key)
            item[key + "_mean"] = mean
            item[key + "_std"] = std
        summary.append(item)
    write_csv(os.path.join(out_dir, "summary_mean_std.csv"), summary)

    effects = []
    for route in ("route_a", "route_b"):
        event = {r["replicate"]: r for r in groups[(route, "event_0.25_2.0")]}
        middle = {r["replicate"]: r for r in groups[(route, "uniform_mid_0.7071")]}
        for rep in sorted(event):
            a, b = middle[rep], event[rep]
            effects.append({
                "route": route,
                "replicate": rep,
                "comparison": "event_minus_uniform_mid",
                "lookback_fixation_difference_percentage_points": 100.0 * (b["lookback_fixation_ratio"] - a["lookback_fixation_ratio"]),
                "lookback_error_difference_deg": b["lookback_mean_error_deg"] - a["lookback_mean_error_deg"],
                "nonlookback_margin_difference_deg": b["nonlookback_mean_margin_deg"] - a["nonlookback_mean_margin_deg"],
                "fov_difference_percentage_points": 100.0 * (b["overall_fov_violation_ratio"] - a["overall_fov_violation_ratio"]),
                "new_area_difference_m2": b["new_area_m2"] - a["new_area_m2"],
                "rate_rms_difference_rad_s": b["camera_rate_rms_rad_s"] - a["camera_rate_rms_rad_s"],
            })
    write_csv(os.path.join(out_dir, "event_minus_mid_effects.csv"), effects)

    with open(os.path.join(out_dir, "table_lookback_midpoint.md"), "w") as stream:
        stream.write("# Event-conditioned versus uniform-mid weighting\n\n")
        stream.write("| Route | Weighting | LB-fix. (%) ↓ | LB error (°) ↑ | Non-LB margin (°) ↑ | FOV viol. (%) ↓ | New area (m²) ↑ | Rate RMS (rad/s) ↓ |\n")
        stream.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for item in summary:
            group = groups[(item["route"], item["configuration"])]
            stream.write(
                f"| {item['route']} | {item['configuration']} | "
                f"{fmt(mean_std(group, 'lookback_fixation_ratio'), 100)} | "
                f"{fmt(mean_std(group, 'lookback_mean_error_deg'))} | "
                f"{fmt(mean_std(group, 'nonlookback_mean_margin_deg'))} | "
                f"{fmt(mean_std(group, 'overall_fov_violation_ratio'), 100, 3)} | "
                f"{fmt(mean_std(group, 'new_area_m2'))} | "
                f"{fmt(mean_std(group, 'camera_rate_rms_rad_s'), digits=3)} |\n"
            )
    print(out_dir)


if __name__ == "__main__":
    main()
