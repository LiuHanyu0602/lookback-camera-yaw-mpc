#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_rrt_yaw_logger.py

A non-MPC sampling-based / RRT-style camera-yaw baseline for look-back-aware
target following.

This node reuses the same sensing, visibility, map-gain, keypoint-gain and
logging infrastructure from active_camera_full_mpc_logger.py, but replaces the
beam-search MPC solver with a random-tree yaw planner.

It is intended as a non-MPC baseline:
  - no deterministic receding-horizon beam search
  - random tree expansion in camera pan-angle space
  - same pan/rate/acceleration constraints
  - same metric logging format for fair comparison
"""

import math
import random
import time

import rospy

from active_camera_full_mpc_logger import ActiveCameraFullMPCLogger


class ActiveCameraRRTYawLogger(ActiveCameraFullMPCLogger):
    def __init__(self):
        super(ActiveCameraRRTYawLogger, self).__init__()

        # RRT / sampling parameters
        self.rrt_samples = int(rospy.get_param("~rrt_samples", 180))
        self.rrt_goal_bias = float(rospy.get_param("~rrt_goal_bias", 0.25))
        self.rrt_frontier_bias = float(rospy.get_param("~rrt_frontier_bias", 0.25))
        self.rrt_step_scale = float(rospy.get_param("~rrt_step_scale", 1.0))
        self.rrt_seed = int(rospy.get_param("~rrt_seed", 7))

        random.seed(self.rrt_seed)

        rospy.loginfo(
            "active_camera_rrt_yaw_logger started | samples=%d goal_bias=%.2f frontier_bias=%.2f seed=%d",
            self.rrt_samples,
            self.rrt_goal_bias,
            self.rrt_frontier_bias,
            self.rrt_seed
        )

    def sample_biased_angle(self, pred):
        """
        Sample a pan angle. The distribution is intentionally mixed:
          1. target-biased samples help maintain visibility
          2. side/frontier-biased samples explore environment
          3. uniform samples maintain RRT-style exploration
        """
        if pred is None:
            return random.uniform(self.pan_min, self.pan_max)

        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred
        u = random.random()

        # Target-biased sample: around target_rel but with jitter
        if u < self.rrt_goal_bias:
            xi = target_rel + random.gauss(0.0, math.radians(12.0))
            return self.clamp(xi, self.pan_min, self.pan_max)

        # Frontier / side-biased sample: deliberately look to either side
        if u < self.rrt_goal_bias + self.rrt_frontier_bias:
            side = random.choice([-1.0, 1.0])
            xi = target_rel + side * random.uniform(math.radians(18.0), math.radians(45.0))
            return self.clamp(xi, self.pan_min, self.pan_max)

        # Pure random exploration
        return random.uniform(self.pan_min, self.pan_max)

    def steer(self, from_xi, to_xi):
        """
        RRT-style steering in 1D pan-angle space.
        """
        max_step = self.rrt_step_scale * self.omega_max * self.horizon_dt
        delta = self.wrap(to_xi - from_xi)

        if abs(delta) <= max_step:
            return self.clamp(to_xi, self.pan_min, self.pan_max)

        xi_new = from_xi + math.copysign(max_step, delta)
        return self.clamp(xi_new, self.pan_min, self.pan_max)

    def choose_best_sequence(self):
        """
        Random-tree yaw planner.

        Tree node:
          {
            "cost": accumulated cost,
            "seq": list of pan commands,
            "xi": current pan,
            "omega": current pan velocity,
            "terms": last-step cost terms
          }

        Return format is identical to ActiveCameraFullMPCLogger.choose_best_sequence().
        """
        now_base = rospy.Time.now().to_sec()

        root = {
            "cost": 0.0,
            "seq": [],
            "xi": self.current_pan,
            "omega": self.current_omega,
            "terms": None,
        }

        nodes = [root]
        terminal_nodes = []

        sequences_evaluated = 0
        feasible_expansions = 0

        for _ in range(max(1, self.rrt_samples)):
            # Pick an existing node to expand.
            parent = random.choice(nodes)

            depth = len(parent["seq"])
            if depth >= self.horizon_steps:
                terminal_nodes.append(parent)
                continue

            tau = (depth + 1) * self.horizon_dt
            pred = self.predict_state(tau)
            if pred is None:
                continue

            sample_xi = self.sample_biased_angle(pred)
            xi = self.steer(parent["xi"], sample_xi)

            sequences_evaluated += 1

            omega = (xi - parent["xi"]) / max(self.horizon_dt, 1e-6)
            alpha = (omega - parent["omega"]) / max(self.horizon_dt, 1e-6)

            if abs(omega) > self.omega_max + 1e-9:
                continue
            if abs(alpha) > self.alpha_max + 1e-9:
                continue

            feasible_expansions += 1

            now_pred = now_base + tau
            terms = self.step_cost_terms(
                xi=xi,
                prev_xi=parent["xi"],
                omega=omega,
                prev_omega=parent["omega"],
                pred=pred,
                now_sec=now_pred
            )

            child = {
                "cost": parent["cost"] + terms["total"],
                "seq": parent["seq"] + [xi],
                "xi": xi,
                "omega": omega,
                "terms": terms,
            }

            nodes.append(child)

            if len(child["seq"]) >= self.horizon_steps:
                terminal_nodes.append(child)

        candidates = terminal_nodes if terminal_nodes else [n for n in nodes if n["seq"]]

        if not candidates:
            fallback_xi = self.clamp(self.current_pan, self.pan_min, self.pan_max)
            pred0 = self.predict_state(0.0)
            if pred0 is not None:
                terms = self.step_cost_terms(
                    fallback_xi,
                    self.current_pan,
                    self.current_omega,
                    self.current_omega,
                    pred0,
                    rospy.Time.now().to_sec()
                )
                return fallback_xi, [fallback_xi], terms["total"], terms, sequences_evaluated, feasible_expansions

            return 0.0, [0.0], 0.0, None, sequences_evaluated, feasible_expansions

        best = min(candidates, key=lambda n: n["cost"])
        best_seq = best["seq"]
        best_cost = best["cost"]

        # Recompute first-step terms for logging.
        pred0 = self.predict_state(0.0)
        xi0 = best_seq[0]
        omega0 = (xi0 - self.current_pan) / max(self.horizon_dt, 1e-6)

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
            first_terms = best["terms"]

        return xi0, best_seq, best_cost, first_terms, sequences_evaluated, feasible_expansions


if __name__ == "__main__":
    node = ActiveCameraRRTYawLogger()
    node.run()
