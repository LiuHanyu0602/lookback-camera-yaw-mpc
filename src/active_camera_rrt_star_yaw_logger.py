#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_rrt_star_yaw_logger.py

Informed RRT*-Yaw baseline for active camera yaw control.

This is a sampling-based RRT*-style variant:
  - builds a random tree in camera pan-angle space
  - uses target-biased and side/frontier-biased informed samples
  - performs best-parent selection among nearby nodes, which is the key
    RRT*-style improvement over basic RRT
  - evaluates the same visibility/map/keypoint/fixation costs as Proposed MPC
  - executes the first command of the best terminal sequence

It is used as an RRT* variant baseline, not as an ablation of the proposed MPC.
"""

import math
import random
import rospy

from active_camera_full_mpc_logger import ActiveCameraFullMPCLogger


class ActiveCameraRRTStarYawLogger(ActiveCameraFullMPCLogger):
    def __init__(self):
        super(ActiveCameraRRTStarYawLogger, self).__init__()

        self.rrt_star_samples = int(rospy.get_param("~rrt_star_samples", 260))
        self.rrt_star_goal_bias = float(rospy.get_param("~rrt_star_goal_bias", 0.30))
        self.rrt_star_side_bias = float(rospy.get_param("~rrt_star_side_bias", 0.25))
        self.rrt_star_rewire_radius = float(rospy.get_param("~rrt_star_rewire_radius", 0.22))
        self.rrt_star_step_scale = float(rospy.get_param("~rrt_star_step_scale", 1.0))
        self.rrt_star_seed = int(rospy.get_param("~rrt_star_seed", 31))

        random.seed(self.rrt_star_seed)

        rospy.loginfo(
            "active_camera_rrt_star_yaw_logger started | samples=%d goal_bias=%.2f side_bias=%.2f radius=%.3f seed=%d",
            self.rrt_star_samples,
            self.rrt_star_goal_bias,
            self.rrt_star_side_bias,
            self.rrt_star_rewire_radius,
            self.rrt_star_seed
        )

    def informed_sample(self, pred):
        """
        Informed sampling distribution:
          1. target-relative samples maintain visibility
          2. side/frontier-like samples encourage environment observation
          3. uniform samples maintain exploration
        """
        if pred is None:
            return random.uniform(self.pan_min, self.pan_max)

        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred
        u = random.random()

        if u < self.rrt_star_goal_bias:
            xi = target_rel + random.gauss(0.0, math.radians(10.0))
            return self.clamp(xi, self.pan_min, self.pan_max)

        if u < self.rrt_star_goal_bias + self.rrt_star_side_bias:
            side = random.choice([-1.0, 1.0])
            xi = target_rel + side * random.uniform(math.radians(15.0), math.radians(42.0))
            return self.clamp(xi, self.pan_min, self.pan_max)

        return random.uniform(self.pan_min, self.pan_max)

    def steer(self, from_xi, to_xi):
        max_step = self.rrt_star_step_scale * self.omega_max * self.horizon_dt
        delta = self.wrap(to_xi - from_xi)

        if abs(delta) <= max_step:
            return self.clamp(to_xi, self.pan_min, self.pan_max)

        xi_new = from_xi + math.copysign(max_step, delta)
        return self.clamp(xi_new, self.pan_min, self.pan_max)

    def edge_cost(self, parent, xi, depth):
        """
        Evaluate the edge from parent to xi at tree depth depth.
        depth is 1-based for the new child node.
        """
        dt = max(self.horizon_dt, 1e-6)
        omega = (xi - parent["xi"]) / dt
        alpha = (omega - parent["omega"]) / dt

        if abs(omega) > self.omega_max + 1e-9:
            return None
        if abs(alpha) > self.alpha_max + 1e-9:
            return None

        tau = depth * self.horizon_dt
        pred = self.predict_state(tau)
        if pred is None:
            return None

        terms = self.step_cost_terms(
            xi=xi,
            prev_xi=parent["xi"],
            omega=omega,
            prev_omega=parent["omega"],
            pred=pred,
            now_sec=rospy.Time.now().to_sec() + tau
        )

        return terms, omega

    def reconstruct_sequence(self, nodes, idx):
        seq = []
        while idx is not None:
            node = nodes[idx]
            if node["depth"] > 0:
                seq.append(node["xi"])
            idx = node["parent"]
        seq.reverse()
        return seq

    def choose_best_sequence(self):
        root = {
            "xi": self.current_pan,
            "omega": self.current_omega,
            "cost": 0.0,
            "depth": 0,
            "parent": None,
            "terms": None,
        }

        nodes = [root]
        terminal_indices = []

        sequences_evaluated = 0
        feasible_count = 0

        for _ in range(max(1, self.rrt_star_samples)):
            expandable = [i for i, n in enumerate(nodes) if n["depth"] < self.horizon_steps]
            if not expandable:
                break

            # Pick a random expandable node, then sample for the next depth.
            rand_parent_idx = random.choice(expandable)
            rand_parent = nodes[rand_parent_idx]
            new_depth = rand_parent["depth"] + 1

            pred = self.predict_state(new_depth * self.horizon_dt)
            if pred is None:
                continue

            x_rand = self.informed_sample(pred)
            x_new = self.steer(rand_parent["xi"], x_rand)

            # RRT*-style best parent selection:
            # among nearby nodes at previous depth, choose the parent giving the lowest total cost.
            candidate_parent_indices = [
                i for i, n in enumerate(nodes)
                if n["depth"] == new_depth - 1
                and abs(self.wrap(n["xi"] - x_new)) <= self.rrt_star_rewire_radius
            ]

            if not candidate_parent_indices:
                candidate_parent_indices = [rand_parent_idx]

            best_parent_idx = None
            best_total_cost = None
            best_terms = None
            best_omega = None

            for pi in candidate_parent_indices:
                parent = nodes[pi]
                sequences_evaluated += 1

                result = self.edge_cost(parent, x_new, new_depth)
                if result is None:
                    continue

                terms, omega = result
                feasible_count += 1
                total_cost = parent["cost"] + terms["total"]

                if best_total_cost is None or total_cost < best_total_cost:
                    best_total_cost = total_cost
                    best_parent_idx = pi
                    best_terms = terms
                    best_omega = omega

            if best_parent_idx is None:
                continue

            child = {
                "xi": x_new,
                "omega": best_omega,
                "cost": best_total_cost,
                "depth": new_depth,
                "parent": best_parent_idx,
                "terms": best_terms,
            }

            nodes.append(child)
            child_idx = len(nodes) - 1

            if new_depth >= self.horizon_steps:
                terminal_indices.append(child_idx)

            # Local RRT*-style rewiring of next-depth children through the new child.
            # This is conservative and only rewires nodes one level deeper.
            next_depth = new_depth + 1
            if next_depth <= self.horizon_steps:
                near_children = [
                    i for i, n in enumerate(nodes)
                    if n["depth"] == next_depth
                    and abs(self.wrap(n["xi"] - x_new)) <= self.rrt_star_rewire_radius
                ]

                for ci in near_children:
                    old_child = nodes[ci]
                    result = self.edge_cost(child, old_child["xi"], next_depth)
                    if result is None:
                        continue

                    terms, omega = result
                    new_cost = child["cost"] + terms["total"]

                    if new_cost < old_child["cost"]:
                        old_child["parent"] = child_idx
                        old_child["omega"] = omega
                        old_child["cost"] = new_cost
                        old_child["terms"] = terms

        candidates = terminal_indices
        if not candidates:
            candidates = [i for i, n in enumerate(nodes) if n["depth"] > 0]

        if not candidates:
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

        best_idx = min(candidates, key=lambda i: nodes[i]["cost"])
        best_seq = self.reconstruct_sequence(nodes, best_idx)

        if not best_seq:
            xi = self.clamp(self.current_pan, self.pan_min, self.pan_max)
            return xi, [xi], 0.0, None, sequences_evaluated, feasible_count

        xi0 = best_seq[0]

        # Recompute first-step terms for logging at current prediction.
        dt = max(self.horizon_dt, 1e-6)
        omega0 = (xi0 - self.current_pan) / dt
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
            first_terms = nodes[best_idx]["terms"]

        return xi0, best_seq, nodes[best_idx]["cost"], first_terms, sequences_evaluated, feasible_count


if __name__ == "__main__":
    node = ActiveCameraRRTStarYawLogger()
    node.run()
