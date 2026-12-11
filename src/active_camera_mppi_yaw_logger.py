#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_mppi_yaw_logger.py

MPPI-Yaw baseline for active camera yaw control.

This is a stochastic optimal-control baseline:
  - samples multiple yaw-rate command sequences
  - rolls them out over a short horizon
  - evaluates the same visibility/map/keypoint/fixation costs as Proposed MPC
  - computes a softmin / path-integral weighted command
  - executes the first control action

It is used as an external model-predictive stochastic control baseline.
"""

import math
import random
import rospy

from active_camera_full_mpc_logger import ActiveCameraFullMPCLogger


class ActiveCameraMPPIYawLogger(ActiveCameraFullMPCLogger):
    def __init__(self):
        super(ActiveCameraMPPIYawLogger, self).__init__()

        self.mppi_samples = int(rospy.get_param("~mppi_samples", 160))
        self.mppi_lambda = float(rospy.get_param("~mppi_lambda", 2.0))
        self.mppi_noise_std = float(rospy.get_param("~mppi_noise_std", 0.35))
        self.mppi_seed = int(rospy.get_param("~mppi_seed", 77))
        self.mppi_target_bias = float(rospy.get_param("~mppi_target_bias", 0.30))
        self.mppi_keep_ratio = float(rospy.get_param("~mppi_keep_ratio", 0.25))

        random.seed(self.mppi_seed)

        # nominal control sequence, receding horizon
        self.nominal_u = [0.0 for _ in range(self.horizon_steps)]

        rospy.loginfo(
            "active_camera_mppi_yaw_logger started | samples=%d lambda=%.3f noise_std=%.3f seed=%d",
            self.mppi_samples,
            self.mppi_lambda,
            self.mppi_noise_std,
            self.mppi_seed
        )

    def rollout_sequence(self, u_seq):
        now = rospy.Time.now().to_sec()
        dt = max(self.horizon_dt, 1e-6)

        xi = self.current_pan
        prev_xi = self.current_pan
        omega_prev = self.current_omega

        total = 0.0
        seq_xi = []
        first_terms = None
        feasible = True

        for k, omega_cmd in enumerate(u_seq):
            tau = (k + 1) * dt

            omega = self.clamp(omega_cmd, -self.omega_max, self.omega_max)
            alpha = (omega - omega_prev) / dt

            if abs(alpha) > self.alpha_max + 1e-9:
                feasible = False
                total += 1e4 + 100.0 * (abs(alpha) - self.alpha_max)

            xi = self.clamp(xi + omega * dt, self.pan_min, self.pan_max)

            pred = self.predict_state(tau)
            if pred is None:
                feasible = False
                total += 1e4
                seq_xi.append(xi)
                continue

            terms = self.step_cost_terms(
                xi=xi,
                prev_xi=prev_xi,
                omega=omega,
                prev_omega=omega_prev,
                pred=pred,
                now_sec=now + tau
            )

            total += terms["total"]

            if k == 0:
                first_terms = terms

            seq_xi.append(xi)
            prev_xi = xi
            omega_prev = omega

        return total, seq_xi, first_terms, feasible

    def target_guided_nominal(self):
        pred0 = self.predict_state(0.0)
        if pred0 is None:
            return [0.0 for _ in range(self.horizon_steps)]

        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred0
        err = self.wrap(target_rel - self.current_pan)

        u0 = self.clamp(err / max(self.horizon_dt, 1e-6), -self.omega_max, self.omega_max)

        seq = []
        val = u0
        for _ in range(self.horizon_steps):
            seq.append(val)
            val *= 0.75
        return seq

    def choose_best_sequence(self):
        dt = max(self.horizon_dt, 1e-6)

        target_nominal = self.target_guided_nominal()

        samples = []
        sequences_evaluated = 0
        feasible_count = 0

        # Always include zero, previous nominal, and target-guided nominal.
        base_candidates = [
            [0.0 for _ in range(self.horizon_steps)],
            list(self.nominal_u),
            target_nominal,
        ]

        for u in base_candidates:
            cost, seq_xi, first_terms, feasible = self.rollout_sequence(u)
            samples.append((cost, u, seq_xi, first_terms))
            sequences_evaluated += 1
            if feasible:
                feasible_count += 1

        for _ in range(max(1, self.mppi_samples)):
            u = []

            for k in range(self.horizon_steps):
                if random.random() < self.mppi_target_bias:
                    base = target_nominal[k]
                else:
                    base = self.nominal_u[k]

                noise = random.gauss(0.0, self.mppi_noise_std)
                uk = self.clamp(base + noise, -self.omega_max, self.omega_max)
                u.append(uk)

            cost, seq_xi, first_terms, feasible = self.rollout_sequence(u)

            samples.append((cost, u, seq_xi, first_terms))
            sequences_evaluated += 1
            if feasible:
                feasible_count += 1

        samples.sort(key=lambda x: x[0])

        keep_n = max(5, int(len(samples) * self.mppi_keep_ratio))
        elite = samples[:keep_n]

        min_cost = elite[0][0]
        weights = []
        for cost, u, seq_xi, first_terms in elite:
            w = math.exp(-(cost - min_cost) / max(self.mppi_lambda, 1e-6))
            weights.append(w)

        w_sum = sum(weights)
        if w_sum <= 1e-12:
            best_cost, best_u, best_seq, best_terms = elite[0]
            u_mppi = best_u
        else:
            u_mppi = []
            for k in range(self.horizon_steps):
                val = 0.0
                for w, item in zip(weights, elite):
                    cost, u, seq_xi, first_terms = item
                    val += w * u[k]
                u_mppi.append(val / w_sum)

            best_cost, best_u, best_seq, best_terms = elite[0]

        # Receding nominal update.
        if self.horizon_steps > 1:
            self.nominal_u = u_mppi[1:] + [u_mppi[-1]]
        else:
            self.nominal_u = [u_mppi[0]]

        # Execute the first weighted control.
        omega0 = self.clamp(u_mppi[0], -self.omega_max, self.omega_max)
        xi0 = self.clamp(self.current_pan + omega0 * dt, self.pan_min, self.pan_max)

        pred0 = self.predict_state(0.0)
        if pred0 is not None:
            first_terms = self.step_cost_terms(
                xi=xi0,
                prev_xi=self.current_pan,
                omega=omega0,
                prev_omega=self.current_omega,
                pred=pred0,
                now_sec=rospy.Time.now().to_sec()
            )
        else:
            first_terms = best_terms

        if best_seq:
            seq = [xi0] + best_seq[1:]
        else:
            seq = [xi0]

        return xi0, seq, best_cost, first_terms, sequences_evaluated, feasible_count


if __name__ == "__main__":
    node = ActiveCameraMPPIYawLogger()
    node.run()
