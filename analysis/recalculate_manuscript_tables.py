#!/usr/bin/env python3
"""Recalculate the two historical manuscript tables from raw v10c logs."""

import csv
import math
import os
import statistics


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results_teacher_revision", "historical_tables_recalculated")
FOV_HALF = math.radians(30.0)
FIX_TH = math.radians(8.0)


TABLE_I = [
    ("Target-only", "results_v10c_20260612/exp_v10c_target_only_20260612_003522.csv"),
    ("Fixed-offset", "results_v10c_20260612/exp_v10c_fixed_offset_20260612_004351.csv"),
    ("Normal MPC", "results_v10c_20260612/exp_v10c_normal_mpc_20260612_144807.csv"),
    ("Proposed full MPC", "results_v10c_20260612/exp_v10c_proposed_full_mpc_20260612_145622.csv"),
]

TABLE_II = [
    ("RRT-Yaw", "results_v10c_variant_baselines_teacher_report_20260614/exp_v10c_rrt_yaw_20260613_133849.csv"),
    ("Informed RRT*-Yaw", "results_v10c_variant_baselines_teacher_report_20260614/exp_v10c_rrt_star_yaw_20260614_143214.csv"),
    ("DWA-Yaw", "results_v10c_variant_baselines_teacher_report_20260614/exp_v10c_dwa_yaw_20260613_142341.csv"),
    ("Adaptive DWA-Yaw", "results_v10c_variant_baselines_teacher_report_20260614/exp_v10c_adaptive_dwa_yaw_20260614_144536.csv"),
    ("MPPI-Yaw", "results_v10c_variant_baselines_teacher_report_20260614/exp_v10c_mppi_yaw_20260614_145804.csv"),
    ("Proposed full MPC", "results_v10c_variant_baselines_teacher_report_20260614/exp_v10c_proposed_full_mpc_20260612_145622.csv"),
]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = q * (len(values) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def read(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def floats(rows, key):
    out = []
    for row in rows:
        try:
            out.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def summarize(method, relative_path):
    path = os.path.join(ROOT, relative_path)
    rows = read(path)
    errors = []
    for row in rows:
        try:
            errors.append(abs(wrap(float(row["cmd_xi"]) - float(row["target_rel"]))))
        except (KeyError, TypeError, ValueError):
            pass

    if rows and "lookback_indicator" in rows[0]:
        lookback = [int(float(r["lookback_indicator"])) for r in rows]
    else:
        lookback = [int((float(r["ros_time"]) % 8.0) <= 1.5) for r in rows]

    fixation = [int(e <= FIX_TH) for e in errors]
    lb_count = sum(lookback[:len(fixation)])
    lb_fix = (
        sum(f * b for f, b in zip(fixation, lookback)) / lb_count
        if lb_count else None
    )
    map_gain = statistics.fmean(floats(rows, "map_gain")) if rows and "map_gain" in rows[0] else None
    key_gain = statistics.fmean(floats(rows, "keypoint_gain")) if rows and "keypoint_gain" in rows[0] else None
    solve = floats(rows, "solve_ms")
    deadline = floats(rows, "deadline_miss")

    return {
        "method": method,
        "source_csv": relative_path,
        "samples": len(rows),
        "angular_fov_violation_ratio": statistics.fmean(int(e > FOV_HALF) for e in errors),
        "fixation_ratio": statistics.fmean(fixation),
        "lookback_fixation_conditional": lb_fix,
        "lookback_samples": lb_count,
        "mean_map_reward": map_gain,
        "mean_keypoint_reward": key_gain,
        "solve_p95_ms": quantile(solve, 0.95),
        "deadline_miss_ratio": statistics.fmean(deadline) if deadline else None,
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(value, digits=4, scale=1.0):
    return "N/A" if value is None else f"{value * scale:.{digits}f}"


def markdown_table(rows):
    lines = [
        "| Method | FOV viol. (%) ↓ | Fix. (%) ↓ | Conditional LB-fix. (%) ↓ | Map reward ↑ | Key reward (×10³) ↑ | Solve p95 (ms) ↓ | Miss (%) ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {method} | {fov} | {fix} | {lb} | {mapg} | {keyg} | {solve} | {miss} |".format(
                method=r["method"],
                fov=f(r["angular_fov_violation_ratio"], 2, 100),
                fix=f(r["fixation_ratio"], 2, 100),
                lb=f(r["lookback_fixation_conditional"], 2, 100),
                mapg=f(r["mean_map_reward"], 4),
                keyg=f(r["mean_keypoint_reward"], 3, 1000),
                solve=f(r["solve_p95_ms"], 1),
                miss=f(r["deadline_miss_ratio"], 2, 100),
            )
        )
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    table_i = [summarize(*item) for item in TABLE_I]
    table_ii = [summarize(*item) for item in TABLE_II]
    write_csv(os.path.join(OUT, "table_i_recalculated.csv"), table_i)
    write_csv(os.path.join(OUT, "table_ii_recalculated.csv"), table_ii)
    with open(os.path.join(OUT, "historical_tables_recalculated.md"), "w") as stream:
        stream.write("# Recalculated historical v10c tables\n\n")
        stream.write("`N/A` means the historical logger did not record the metric; it is not zero. J_cost is removed because its max-normalization is comparison-pool dependent.\n\n")
        stream.write("## Table I Historical ablation\n\n")
        stream.write(markdown_table(table_i) + "\n\n")
        stream.write("## Table II Historical variant baselines\n\n")
        stream.write(markdown_table(table_ii) + "\n")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
