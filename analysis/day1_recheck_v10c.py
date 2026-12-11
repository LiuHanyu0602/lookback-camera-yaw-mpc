#!/usr/bin/env python3
"""Day-1 audit of the original v10c tables.

This script is intentionally read-only with respect to the original experiment
directories.  It recomputes visibility/fixation metrics from raw logs and writes
new audit artifacts to results_teacher_revision/day1_v10c_recheck.
"""

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results_v10c_20260612"
TEACHER_DIR = ROOT / "results_v10c_teacher_report_20260613"
OUT_DIR = ROOT / "results_teacher_revision" / "day1_v10c_recheck"

FOV_DEG = 60.0
FIXATION_DEG = 8.0
LOOKBACK_PERIOD_S = 8.0
LOOKBACK_DURATION_S = 1.5

METHODS = {
    "Target-only": "exp_v10c_target_only_20260612_003522.csv",
    "Fixed-offset": "exp_v10c_fixed_offset_20260612_004351.csv",
    "Normal MPC": "exp_v10c_normal_mpc_20260612_144807.csv",
    "Proposed full MPC": "exp_v10c_proposed_full_mpc_20260612_145622.csv",
}


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def mean(values):
    return sum(values) / len(values) if values else None


def read_csv(path):
    with path.open("r", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(method, filename):
    path = RAW_DIR / filename
    rows = read_csv(path)
    fields = set(rows[0]) if rows else set()

    errors = [
        abs(wrap(float(row["cmd_xi"]) - float(row["target_rel"])))
        for row in rows
    ]
    fixation = [int(error <= math.radians(FIXATION_DEG)) for error in errors]
    fov_violation = [int(error > math.radians(FOV_DEG / 2.0)) for error in errors]

    if "lookback_indicator" in fields:
        lookback = [int(float(row["lookback_indicator"]) > 0.5) for row in rows]
        lookback_source = "logged"
    else:
        lookback = [
            int((float(row["ros_time"]) % LOOKBACK_PERIOD_S) <= LOOKBACK_DURATION_S)
            for row in rows
        ]
        lookback_source = "reconstructed_periodic_8.0s_1.5s"

    lookback_samples = sum(lookback)
    fixation_during_lookback = sum(
        fix * event for fix, event in zip(fixation, lookback)
    )
    conditional_lb_fixation = (
        fixation_during_lookback / lookback_samples if lookback_samples else None
    )
    joint_lb_fixation = fixation_during_lookback / len(rows) if rows else None

    map_values = (
        [float(row["map_gain"]) for row in rows]
        if "map_gain" in fields
        else []
    )
    key_values = (
        [float(row["keypoint_gain"]) for row in rows]
        if "keypoint_gain" in fields
        else []
    )

    return {
        "method": method,
        "source_file": str(path.relative_to(ROOT)),
        "samples": len(rows),
        "lookback_samples": lookback_samples,
        "lookback_duty_ratio": mean(lookback),
        "lookback_source": lookback_source,
        "fov_violation_ratio": mean(fov_violation),
        "fixation_ratio": mean(fixation),
        "lb_fixation_conditional": conditional_lb_fixation,
        "lb_fixation_joint_all_time": joint_lb_fixation,
        "map_gain_status": "measured" if map_values else "not_logged",
        "mean_map_gain": mean(map_values),
        "keypoint_gain_status": "measured" if key_values else "not_logged",
        "mean_keypoint_gain": mean(key_values),
    }


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def jcost_diagnostics():
    results = []
    for pool_name, source in (
        ("four_method_ablation_pool", RAW_DIR / "v10c_metrics_summary.csv"),
        ("eight_method_extended_pool", TEACHER_DIR / "v10c_all_methods_summary.csv"),
    ):
        rows = read_csv(source)
        for row in rows:
            if row["method"] != "Proposed full MPC":
                continue
            results.append({
                "normalization_pool": pool_name,
                "source_file": str(source.relative_to(ROOT)),
                "number_of_methods": len(rows),
                "proposed_map_norm": row["map_gain_norm"],
                "proposed_keypoint_norm": row["keypoint_gain_norm"],
                "proposed_J_cost": row["J_cost"],
            })
    return results


def fmt(value, digits=6):
    if value is None:
        return "NA"
    if isinstance(value, str):
        return value
    return f"{value:.{digits}f}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = [summarize(method, filename) for method, filename in METHODS.items()]

    metric_fields = list(summaries[0].keys())
    write_csv(OUT_DIR / "recalculated_primary_metrics.csv", summaries, metric_fields)

    j_rows = jcost_diagnostics()
    write_csv(OUT_DIR / "jcost_pool_diagnostics.csv", j_rows, list(j_rows[0].keys()))

    lines = [
        "# Day-1 v10c table recheck",
        "",
        "Original raw CSV files were read only; no original result was overwritten.",
        "",
        "## Recalculated metrics",
        "",
        "| Method | FOV violation | Fixation | LB fixation (conditional) | LB fixation (joint) | LB samples | Map gain | Map status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summaries:
        lines.append(
            "| {method} | {fov} | {fix} | {lb_cond} | {lb_joint} | {lb_n} | {map_gain} | {map_status} |".format(
                method=row["method"],
                fov=fmt(row["fov_violation_ratio"]),
                fix=fmt(row["fixation_ratio"]),
                lb_cond=fmt(row["lb_fixation_conditional"]),
                lb_joint=fmt(row["lb_fixation_joint_all_time"]),
                lb_n=row["lookback_samples"],
                map_gain=fmt(row["mean_map_gain"]),
                map_status=row["map_gain_status"],
            )
        )

    lines.extend([
        "",
        "Conditional LB fixation is sum(fixation * lookback) / sum(lookback).",
        "Joint LB fixation is sum(fixation * lookback) / N and is not the requested conditional rate.",
        "For logs without lookback_indicator, the original 8.0 s / 1.5 s periodic schedule is reconstructed from ros_time.",
        "",
        "## Why J_cost differs",
        "",
        "| Normalization pool | Methods | Proposed map norm | Proposed key norm | Proposed J_cost |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in j_rows:
        lines.append(
            f"| {row['normalization_pool']} | {row['number_of_methods']} | "
            f"{float(row['proposed_map_norm']):.6f} | {float(row['proposed_keypoint_norm']):.6f} | "
            f"{float(row['proposed_J_cost']):.6f} |"
        )

    lines.extend([
        "",
        "The max-normalized keypoint reward changes when the comparison pool changes, so J_cost is pool-dependent.",
        "",
        "## Fixed-offset map gain",
        "",
        "The fixed-offset raw logger has no map_gain or keypoint_gain columns. The historical summarizer converted missing columns to 0.0. Therefore the published zero is a missing measurement, not evidence of zero map information gain.",
        "",
        "## Required next run",
        "",
        "Use one method-independent evaluator/logger for all methods. It must record the same visibility, lookback, map coverage/information, camera motion, route progress, collision, and runtime fields. Then rerun the original route with identical reset and duration conditions.",
    ])
    (OUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote audit outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
