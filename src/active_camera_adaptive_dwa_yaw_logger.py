#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_adaptive_dwa_yaw_logger.py

Adaptive DWA-Yaw baseline for active camera yaw control.

This is a DWA-style variant:
  - samples candidate yaw velocities inside a dynamic window
  - adapts the search window according to target FOV margin
  - uses short-horizon rollout
  - evaluates the same visibility/map/keypoint/fixation costs as Proposed MPC
  - executes the first pan command of the best rollout
"""

import math
import rospy

from active_camera_full_mpc_logger import ActiveCameraFullMPCLogger


class ActiveCameraAdaptiveDWAYawLogger(ActiveCameraFullMPCLogger):
    def __init__(self):
        super(ActiveCameraAdaptiveDWAYawLogger, self).__init__()

        self.adwa_omega_samples = int(rospy.get_param("~adwa_omega_samples", 41))
        self.adwa_extra_margin_deg = float(rospy.get_param("~adwa_extra_margin_deg", 8.0))
        self.adwa_visibility_boost = float(rospy.get_param("~adwa_visibility_boost", 2.0))
        self.adwa_info_boost = float(rospy.get_param("~adwa_info_boost", 1.3))
        self.adwa_seed_bias = float(rospy.get_param("~adwa_seed_bias", 0.20))

        rospy.loginfo(
            "active_camera_adaptive_dwa_yaw_logger started | omega_samples=%d extra_margin=%.1f vis_boost=%.2f info_boost=%.2f",
            self.adwa_omega_samples,
            self.adwa_extra_margin_deg,
            self.adwa_visibility_boost,
            self.adwa_info_boost
        )

    def linspace(self, a, b, n):
        if n <= 1:
            return [(a + b) * 0.5]
        return [a + (b - a) * i / float(n - 1) for i in range(n)]

    def choose_best_sequence(self):
        now = rospy.Time.now().to_sec()
        dt = max(self.horizon_dt, 1e-6)

        pred0 = self.predict_state(0.0)
        if pred0 is None:
            xi = self.clamp(self.current_pan, self.pan_min, self.pan_max)
            return xi, [xi], 0.0, None, 0, 0

        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred0

        half_fov = math.radians(self.fov_deg * 0.5)
        safe_margin = math.radians(self.fov_margin_deg + self.adwa_extra_margin_deg)
        edge_distance = half_fov - abs(self.wrap(target_rel - self.current_pan))

        # Basic dynamic window from acceleration and yaw-rate constraints.
        omega_low = max(-self.omega_max, self.current_omega - self.alpha_max * dt)
        omega_high = min(self.omega_max, self.current_omega + self.alpha_max * dt)

        # Adaptive expansion: if the target approaches FOV edge, search more aggressively
        # toward target direction.
        if edge_distance < safe_margin:
            direction_to_target = math.copysign(1.0, self.wrap(target_rel - self.current_pan))
            if direction_to_target > 0:
                omega_high = self.omega_max
            else:
                omega_low = -self.omega_max

        # Add a small target-directed velocity candidate.
        target_error = self.wrap(target_rel - self.current_pan)
        target_omega = self.clamp(target_error / dt, -self.omega_max, self.omega_max)

        omegas = self.linspace(omega_low, omega_high, self.adwa_omega_samples)
        omegas += [0.0, target_omega, -target_omega * self.adwa_seed_bias]

        # Unique and sorted.
        omegas = sorted(set([round(float(o), 6) for o in omegas]))

        best_cost = None
        best_seq = None
        best_first_terms = None
        sequences_evaluated = 0
        feasible_count = 0

        for omega0 in omegas:
            xi = self.current_pan
            omega_prev = self.current_omega
            seq = []
            total = 0.0
            feasible = True
            first_terms = None

            # Short-horizon rollout with constant first velocity.
            # Then progressively damp velocity to mimic DWA braking feasibility.
            omega = omega0

            for k in range(self.horizon_steps):
                tau = (k + 1) * dt

                if k > 0:
                    omega *= 0.85

                alpha = (omega - omega_prev) / dt

                if abs(omega) > self.omega_max + 1e-9 or abs(alpha) > self.alpha_max + 1e-9:
                    feasible = False
                    break

                xi_next = self.clamp(xi + omega * dt, self.pan_min, self.pan_max)
                pred = self.predict_state(tau)

                if pred is None:
                    feasible = False
                    break

                terms = self.step_cost_terms(
                    xi=xi_next,
                    prev_xi=xi,
                    omega=omega,
                    prev_omega=omega_prev,
                    pred=pred,
                    now_sec=now + tau
                )

                # Adaptive cost shaping:
                # when target is near FOV boundary, visibility is emphasized;
                # otherwise information gain is mildly emphasized.
                adaptive_total = terms["total"]

                if edge_distance < safe_margin:
                    obs = terms.get("obs", 0.0)
                    adaptive_total += (self.adwa_visibility_boost - 1.0) * self.lambda_obs * obs
                else:
                    map_gain = terms.get("map_gain", 0.0)
                    key_gain = terms.get("keypoint_gain", 0.0)
                    adaptive_total -= (self.adwa_info_boost - 1.0) * (
                        self.lambda_map * map_gain + self.lambda_key * key_gain
                    )

                total += adaptive_total

                if k == 0:
                    first_terms = terms

                seq.append(xi_next)
                xi = xi_next
                omega_prev = omega

            sequences_evaluated += 1

            if not feasible:
                continue

            feasible_count += 1

            if best_cost is None or total < best_cost:
                best_cost = total
                best_seq = seq
                best_first_terms = first_terms

        if best_seq is None:
            xi = self.clamp(self.current_pan, self.pan_min, self.pan_max)
            terms = self.step_cost_terms(
                xi=xi,
                prev_xi=self.current_pan,
                omega=0.0,
                prev_omega=self.current_omega,
                pred=pred0,
                now_sec=now
            )
            return xi, [xi], terms["total"], terms, sequences_evaluated, feasible_count

        return best_seq[0], best_seq, best_cost, best_first_terms, sequences_evaluated, feasible_count


if __name__ == "__main__":
    node = ActiveCameraAdaptiveDWAYawLogger()
    node.run()
