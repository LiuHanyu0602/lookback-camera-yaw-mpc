#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_dwa_yaw_logger.py

DWA-Yaw baseline for active camera yaw control.

This is a Dynamic Window Approach style baseline:
  - sample admissible yaw rates from the current dynamic window
  - roll each yaw-rate command over a short horizon
  - evaluate the same visibility/map/keypoint/fixation costs
  - execute the first pan command of the best rollout

It is a classical local-planning style baseline, not the proposed beam-search MPC.
"""

import math
import rospy

from active_camera_full_mpc_logger import ActiveCameraFullMPCLogger


class ActiveCameraDWAYawLogger(ActiveCameraFullMPCLogger):
    def __init__(self):
        super(ActiveCameraDWAYawLogger, self).__init__()

        self.dwa_omega_samples = int(rospy.get_param("~dwa_omega_samples", 31))
        self.dwa_include_target_seed = bool(rospy.get_param("~dwa_include_target_seed", True))
        self.dwa_include_zero_seed = bool(rospy.get_param("~dwa_include_zero_seed", True))

        rospy.loginfo(
            "active_camera_dwa_yaw_logger started | omega_samples=%d",
            self.dwa_omega_samples
        )

    def make_omega_candidates(self):
        """
        Dynamic window:
          omega in [current_omega - alpha_max*dt, current_omega + alpha_max*dt]
          also clipped by [-omega_max, omega_max].
        """
        dt = max(self.horizon_dt, 1e-6)

        w_min = max(-self.omega_max, self.current_omega - self.alpha_max * dt)
        w_max = min(self.omega_max, self.current_omega + self.alpha_max * dt)

        n = max(3, self.dwa_omega_samples)
        candidates = []

        for i in range(n):
            if n == 1:
                w = self.current_omega
            else:
                w = w_min + (w_max - w_min) * i / float(n - 1)
            candidates.append(w)

        if self.dwa_include_zero_seed:
            candidates.append(0.0)

        if self.dwa_include_target_seed:
            pred = self.predict_state(0.0)
            if pred is not None:
                rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred
                delta = self.wrap(target_rel - self.current_pan)
                w_target = delta / dt
                w_target = max(w_min, min(w_max, w_target))
                candidates.append(w_target)

        # Remove near duplicates.
        uniq = []
        for w in candidates:
            w = max(w_min, min(w_max, w))
            if all(abs(w - u) > 1e-5 for u in uniq):
                uniq.append(w)

        return uniq

    def rollout_constant_omega(self, omega_cmd):
        """
        Roll out a constant yaw-rate command over the horizon.
        """
        dt = max(self.horizon_dt, 1e-6)

        prev_xi = self.current_pan
        prev_omega = self.current_omega

        xi_seq = []
        total_cost = 0.0
        first_terms = None

        now_base = rospy.Time.now().to_sec()

        for k in range(self.horizon_steps):
            alpha = (omega_cmd - prev_omega) / dt

            if abs(omega_cmd) > self.omega_max + 1e-9:
                return False, float("inf"), [], None
            if abs(alpha) > self.alpha_max + 1e-9:
                return False, float("inf"), [], None

            xi = prev_xi + omega_cmd * dt
            xi = self.clamp(xi, self.pan_min, self.pan_max)

            omega_actual = (xi - prev_xi) / dt
            alpha_actual = (omega_actual - prev_omega) / dt

            if abs(omega_actual) > self.omega_max + 1e-9:
                return False, float("inf"), [], None
            if abs(alpha_actual) > self.alpha_max + 1e-9:
                return False, float("inf"), [], None

            tau = (k + 1) * dt
            pred = self.predict_state(tau)
            if pred is None:
                return False, float("inf"), [], None

            terms = self.step_cost_terms(
                xi=xi,
                prev_xi=prev_xi,
                omega=omega_actual,
                prev_omega=prev_omega,
                pred=pred,
                now_sec=now_base + tau
            )

            if first_terms is None:
                pred0 = self.predict_state(0.0)
                if pred0 is not None:
                    first_terms = self.step_cost_terms(
                        xi=xi,
                        prev_xi=self.current_pan,
                        omega=omega_actual,
                        prev_omega=self.current_omega,
                        pred=pred0,
                        now_sec=now_base
                    )
                else:
                    first_terms = terms

            total_cost += terms["total"]
            xi_seq.append(xi)

            prev_xi = xi
            prev_omega = omega_actual

        return True, total_cost, xi_seq, first_terms

    def choose_best_sequence(self):
        omega_candidates = self.make_omega_candidates()

        best_cost = None
        best_seq = None
        best_terms = None

        sequences_evaluated = 0
        feasible_count = 0

        for w in omega_candidates:
            sequences_evaluated += 1
            feasible, cost, xi_seq, first_terms = self.rollout_constant_omega(w)

            if not feasible:
                continue

            feasible_count += 1

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_seq = xi_seq
                best_terms = first_terms

        if best_seq is not None and len(best_seq) > 0:
            return best_seq[0], best_seq, best_cost, best_terms, sequences_evaluated, feasible_count

        # Fallback: keep current pan.
        xi = self.clamp(self.current_pan, self.pan_min, self.pan_max)
        pred0 = self.predict_state(0.0)
        if pred0 is not None:
            terms = self.step_cost_terms(
                xi=xi,
                prev_xi=self.current_pan,
                omega=0.0,
                prev_omega=self.current_omega,
                pred=pred0,
                now_sec=rospy.Time.now().to_sec()
            )
            return xi, [xi], terms["total"], terms, sequences_evaluated, feasible_count

        return xi, [xi], 0.0, None, sequences_evaluated, feasible_count


if __name__ == "__main__":
    node = ActiveCameraDWAYawLogger()
    node.run()
