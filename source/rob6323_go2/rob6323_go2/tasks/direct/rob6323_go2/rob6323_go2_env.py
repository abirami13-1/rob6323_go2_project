# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gymnasium as gym
import math
import torch
import numpy as np
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform
from isaaclab.sensors import ContactSensor
from isaaclab.markers import VisualizationMarkers
import isaaclab.utils.math as math_utils

from .rob6323_go2_env_cfg import Rob6323Go2EnvCfg


class Rob6323Go2Env(DirectRLEnv):
    cfg: Rob6323Go2EnvCfg

    def __init__(self, cfg: Rob6323Go2EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Joint position command (deviation from default joint positions)
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )

        # X/Y linear velocity and yaw angular velocity commands
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)

        # Part 1: Action history for action rate penalization
        # Shape: (num_envs, action_dim, history_length)
        self.last_actions = torch.zeros(
            self.num_envs, 
            gym.spaces.flatdim(self.single_action_space), 
            3, 
            dtype=torch.float, 
            device=self.device, 
            requires_grad=False
        )

        # Part 2: PD control parameters
        self.Kp = torch.tensor([cfg.Kp] * 12, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        self.Kd = torch.tensor([cfg.Kd] * 12, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        self.motor_offsets = torch.zeros(self.num_envs, 12, device=self.device)
        self.torque_limits = cfg.torque_limits

        # Desired joint positions (for PD controller)
        self.desired_joint_pos = torch.zeros(self.num_envs, 12, device=self.device)

        # =============================================================================
        # BONUS TASK: Actuator Friction Model Parameters
        # =============================================================================
        # Initialize friction parameters that will be randomized per episode.
        # These parameters model realistic actuator dynamics by simulating both
        # static (stiction) and viscous friction that resists joint motion.
        #
        # The friction model combines:
        # 1. Static friction (stiction): F_s · tanh(q̇ / 0.1)
        #    - Models the "sticky" behavior when joints start moving
        #    - Uses tanh for smooth transition from static to kinetic friction
        #
        # 2. Viscous friction: μ_v · q̇
        #    - Models velocity-dependent resistance (like damping)
        #    - Linearly proportional to joint velocity
        #
        # These coefficients will be randomized during each episode reset to create
        # a more robust policy that can handle varying actuator dynamics.
        # =============================================================================
        
        # Viscous friction coefficient (μ_v) for each joint
        # Shape: (num_envs, 12) - one coefficient per joint per environment
        self.friction_viscous = torch.zeros(self.num_envs, 12, device=self.device)
        
        # Static friction coefficient (F_s) for each joint
        # Shape: (num_envs, 12) - one coefficient per joint per environment
        self.friction_static = torch.zeros(self.num_envs, 12, device=self.device)
        
        # Velocity scaling factor for tanh function (fixed at 0.1)
        self.friction_velocity_scale = cfg.friction_velocity_scale

        # Logging - Updated to include all new rewards (Parts 1, 4, 5, 6)
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "track_lin_vel_xy_exp",
                "track_ang_vel_z_exp",
                "rew_action_rate",  # Part 1
                "raibert_heuristic",  # Part 4
                "orient",  # Part 5
                "lin_vel_z",  # Part 5
                "dof_vel",  # Part 5
                "ang_vel_xy",  # Part 5
                "feet_clearance",  # Part 6
                "tracking_contacts_shaped_force"  # Part 6
            ]
        }
        
        # Get specific body indices
        self._base_id, _ = self._contact_sensor.find_bodies("base")
        
        # Part 4: Get feet body indices for robot state (positions)
        self._feet_ids = []
        foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        for name in foot_names:
            id_list, _ = self.robot.find_bodies(name)
            self._feet_ids.append(id_list[0])
        
        # Part 6: Get feet indices in the CONTACT SENSOR (for forces)
        self._feet_ids_sensor = []
        for name in foot_names:
            id_list, _ = self._contact_sensor.find_bodies(name)
            self._feet_ids_sensor.append(id_list[0])

        # Part 4: Variables needed for the Raibert heuristic
        self.gait_indices = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.clock_inputs = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.desired_contact_states = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.foot_indices = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        # add ground plane
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clone()
        # Part 2: Compute desired joint positions from policy actions
        self.desired_joint_pos = (
            self.cfg.action_scale * self._actions 
            + self.robot.data.default_joint_pos
        )

    def _apply_action(self) -> None:
        # =============================================================================
        # BONUS TASK: Apply Actuator Friction Model
        # =============================================================================
        # This method now implements the complete actuator friction model that combines
        # static (stiction) and viscous friction. The friction torque is computed and
        # subtracted from the PD controller output before applying to the robot.
        #
        # Algorithm:
        # 1. Compute PD control torque: τ_PD = Kp·(q_des - q) - Kd·q̇
        # 2. Compute stiction torque: τ_stiction = F_s · tanh(q̇ / 0.1)
        # 3. Compute viscous torque: τ_viscous = μ_v · q̇
        # 4. Total friction: τ_friction = τ_stiction + τ_viscous
        # 5. Final torque: τ_final = τ_PD - τ_friction
        # 6. Clip to torque limits and apply to robot
        #
        # This forces the policy to learn to overcome internal joint resistance,
        # significantly narrowing the sim-to-real gap and improving real-world deployment.
        # =============================================================================
        
        # Step 1: Compute base PD control torques
        torques_pd = (
            self.Kp * (self.desired_joint_pos - self.robot.data.joint_pos)
            - self.Kd * self.robot.data.joint_vel
        )
        
        # Step 2: Compute static friction (stiction) component
        # Uses tanh to create a smooth transition from static to kinetic friction
        # The division by friction_velocity_scale (0.1) controls transition sharpness
        tau_stiction = self.friction_static * torch.tanh(
            self.robot.data.joint_vel / self.friction_velocity_scale
        )
        
        # Step 3: Compute viscous friction component
        # Linearly proportional to joint velocity (like damping)
        tau_viscous = self.friction_viscous * self.robot.data.joint_vel
        
        # Step 4: Combine friction components
        tau_friction = tau_stiction + tau_viscous
        
        # Step 5: Subtract friction from PD torques
        # This simulates the motor having to overcome internal resistance
        torques_final = torques_pd - tau_friction
        
        # Step 6: Clip to actuator torque limits and apply
        torques_clipped = torch.clip(
            torques_final,
            -self.torque_limits,
            self.torque_limits,
        )
        
        # Apply the final torques to the robot
        self.robot.set_joint_effort_target(torques_clipped)

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        obs = torch.cat(
            [
                tensor
                for tensor in (
                    self.robot.data.root_lin_vel_b,
                    self.robot.data.root_ang_vel_b,
                    self.robot.data.projected_gravity_b,
                    self._commands,
                    self.robot.data.joint_pos - self.robot.data.default_joint_pos,
                    self.robot.data.joint_vel,
                    self._actions,
                    self.clock_inputs,  # Part 4: Add gait phase info
                )
                if tensor is not None
            ],
            dim=-1,
        )
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # Part 4: Update gait state
        self._step_contact_targets()
        
        # linear velocity tracking (removed step_dt as per tutorial)
        lin_vel_error = torch.sum(torch.square(self._commands[:, :2] - self.robot.data.root_lin_vel_b[:, :2]), dim=1)
        lin_vel_error_mapped = torch.exp(-lin_vel_error / 0.25)
        
        # yaw rate tracking (removed step_dt as per tutorial)
        yaw_rate_error = torch.square(self._commands[:, 2] - self.robot.data.root_ang_vel_b[:, 2])
        yaw_rate_error_mapped = torch.exp(-yaw_rate_error / 0.25)
        
        # Part 1: Action rate penalization
        # First derivative (Current - Last)
        rew_action_rate = torch.sum(torch.square(self._actions - self.last_actions[:, :, 0]), dim=1) * (self.cfg.action_scale ** 2)
        # Second derivative (Current - 2*Last + 2ndLast)
        rew_action_rate += torch.sum(torch.square(self._actions - 2 * self.last_actions[:, :, 0] + self.last_actions[:, :, 1]), dim=1) * (self.cfg.action_scale ** 2)
        
        # Update the prev action hist (roll buffer and insert new action)
        self.last_actions = torch.roll(self.last_actions, 1, 2)
        self.last_actions[:, :, 0] = self._actions[:]
        
        # Part 4: Raibert heuristic reward
        rew_raibert_heuristic = self._reward_raibert_heuristic()
        
        # Part 5: Orientation reward - penalize non-vertical orientation
        # We want gravity to only project onto Z, so penalize X and Y components
        rew_orient = torch.sum(torch.square(self.robot.data.projected_gravity_b[:, :2]), dim=1)
        
        # Part 5: Vertical velocity reward - penalize z-component of base linear velocity
        rew_lin_vel_z = torch.square(self.robot.data.root_lin_vel_b[:, 2])
        
        # Part 5: Joint velocity reward - penalize high joint velocities
        rew_dof_vel = torch.sum(torch.square(self.robot.data.joint_vel), dim=1)
        
        # Part 5: Angular velocity reward - penalize roll/pitch (XY components)
        rew_ang_vel_xy = torch.sum(torch.square(self.robot.data.root_ang_vel_b[:, :2]), dim=1)
        
        # Part 6: Feet clearance and contact force rewards
        rew_feet_clearance = self._reward_feet_clearance()
        rew_tracking_contacts_shaped_force = self._reward_tracking_contacts_shaped_force()
        
        rewards = {
            "track_lin_vel_xy_exp": lin_vel_error_mapped * self.cfg.lin_vel_reward_scale,
            "track_ang_vel_z_exp": yaw_rate_error_mapped * self.cfg.yaw_rate_reward_scale,
            "rew_action_rate": rew_action_rate * self.cfg.action_rate_reward_scale,
            "raibert_heuristic": rew_raibert_heuristic * self.cfg.raibert_heuristic_reward_scale,
            "orient": rew_orient * self.cfg.orient_reward_scale,
            "lin_vel_z": rew_lin_vel_z * self.cfg.lin_vel_z_reward_scale,
            "dof_vel": rew_dof_vel * self.cfg.dof_vel_reward_scale,
            "ang_vel_xy": rew_ang_vel_xy * self.cfg.ang_vel_xy_reward_scale,
            "feet_clearance": rew_feet_clearance * self.cfg.feet_clearance_reward_scale,
            "tracking_contacts_shaped_force": rew_tracking_contacts_shaped_force * self.cfg.tracking_contacts_shaped_force_reward_scale,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        
        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        cstr_termination_contacts = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._base_id], dim=-1), dim=1)[0] > 1.0, dim=1)
        cstr_upsidedown = self.robot.data.projected_gravity_b[:, 2] > 0
        
        # Part 3: Terminate if base is too low
        base_height = self.robot.data.root_pos_w[:, 2]
        cstr_base_height_min = base_height < self.cfg.base_height_min
        
        # Apply all terminations
        died = cstr_termination_contacts | cstr_upsidedown | cstr_base_height_min
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        
        # Part 1: Reset last actions hist
        self.last_actions[env_ids] = 0.0
        
        # Part 4: Reset raibert quantity
        self.gait_indices[env_ids] = 0
        
        # =============================================================================
        # BONUS TASK: Randomize Actuator Friction Parameters
        # =============================================================================
        # At the start of each episode, we sample new friction coefficients from
        # uniform distributions. This domain randomization helps the policy learn
        # to be robust to varying actuator dynamics, which is critical for successful
        # sim-to-real transfer.
        #
        # Randomization ranges (as specified in the task):
        #   μ_v^ε ~ U(0.0, 0.3)  - Viscous friction coefficient
        #   F_s^ε ~ U(0.0, 2.5)  - Static friction (stiction) coefficient
        #
        # Each joint in each environment gets independently sampled coefficients,
        # creating diverse training conditions across the parallel environments.
        # =============================================================================
        
        # Sample viscous friction coefficients: μ_v^ε ~ U(0.0, 0.3)
        self.friction_viscous[env_ids] = torch.rand(
            len(env_ids), 12, device=self.device
        ) * (self.cfg.friction_viscous_max - self.cfg.friction_viscous_min) + self.cfg.friction_viscous_min
        
        # Sample static friction coefficients: F_s^ε ~ U(0.0, 2.5)
        self.friction_static[env_ids] = torch.rand(
            len(env_ids), 12, device=self.device
        ) * (self.cfg.friction_static_max - self.cfg.friction_static_min) + self.cfg.friction_static_min
        
        # Sample new commands
        self._commands[env_ids] = torch.zeros_like(self._commands[env_ids]).uniform_(-1.0, 1.0)
        
        # Reset robot state
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        
        # Logging
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Episode_Termination/base_contact"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self.extras["log"].update(extras)

    # Part 4: Property to get foot positions
    @property
    def foot_positions_w(self) -> torch.Tensor:
        """Returns the feet positions in the world frame.
        Shape: (num_envs, num_feet, 3)
        """
        return self.robot.data.body_pos_w[:, self._feet_ids]

    # Part 4: Gait contact plan
    def _step_contact_targets(self):
        frequencies = 3.0
        phases = 0.5
        offsets = 0.0
        bounds = 0.0
        durations = 0.5 * torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self.gait_indices = torch.remainder(self.gait_indices + self.step_dt * frequencies, 1.0)

        foot_indices = [
            self.gait_indices + phases + offsets + bounds,
            self.gait_indices + offsets,
            self.gait_indices + bounds,
            self.gait_indices + phases
        ]

        self.foot_indices = torch.remainder(torch.cat([foot_indices[i].unsqueeze(1) for i in range(4)], dim=1), 1.0)

        for idxs in foot_indices:
            stance_idxs = torch.remainder(idxs, 1) < durations
            swing_idxs = torch.remainder(idxs, 1) > durations

            idxs[stance_idxs] = torch.remainder(idxs[stance_idxs], 1) * (0.5 / durations[stance_idxs])
            idxs[swing_idxs] = 0.5 + (torch.remainder(idxs[swing_idxs], 1) - durations[swing_idxs]) * (
                        0.5 / (1 - durations[swing_idxs]))

        self.clock_inputs[:, 0] = torch.sin(2 * np.pi * foot_indices[0])
        self.clock_inputs[:, 1] = torch.sin(2 * np.pi * foot_indices[1])
        self.clock_inputs[:, 2] = torch.sin(2 * np.pi * foot_indices[2])
        self.clock_inputs[:, 3] = torch.sin(2 * np.pi * foot_indices[3])

        # von mises distribution
        kappa = 0.07
        smoothing_cdf_start = torch.distributions.normal.Normal(0, kappa).cdf

        smoothing_multiplier_FL = (smoothing_cdf_start(torch.remainder(foot_indices[0], 1.0)) * (
                1 - smoothing_cdf_start(torch.remainder(foot_indices[0], 1.0) - 0.5)) +
                                    smoothing_cdf_start(torch.remainder(foot_indices[0], 1.0) - 1) * (
                                            1 - smoothing_cdf_start(
                                        torch.remainder(foot_indices[0], 1.0) - 0.5 - 1)))
        smoothing_multiplier_FR = (smoothing_cdf_start(torch.remainder(foot_indices[1], 1.0)) * (
                1 - smoothing_cdf_start(torch.remainder(foot_indices[1], 1.0) - 0.5)) +
                                    smoothing_cdf_start(torch.remainder(foot_indices[1], 1.0) - 1) * (
                                            1 - smoothing_cdf_start(
                                        torch.remainder(foot_indices[1], 1.0) - 0.5 - 1)))
        smoothing_multiplier_RL = (smoothing_cdf_start(torch.remainder(foot_indices[2], 1.0)) * (
                1 - smoothing_cdf_start(torch.remainder(foot_indices[2], 1.0) - 0.5)) +
                                    smoothing_cdf_start(torch.remainder(foot_indices[2], 1.0) - 1) * (
                                            1 - smoothing_cdf_start(
                                        torch.remainder(foot_indices[2], 1.0) - 0.5 - 1)))
        smoothing_multiplier_RR = (smoothing_cdf_start(torch.remainder(foot_indices[3], 1.0)) * (
                1 - smoothing_cdf_start(torch.remainder(foot_indices[3], 1.0) - 0.5)) +
                                    smoothing_cdf_start(torch.remainder(foot_indices[3], 1.0) - 1) * (
                                            1 - smoothing_cdf_start(
                                        torch.remainder(foot_indices[3], 1.0) - 0.5 - 1)))

        self.desired_contact_states[:, 0] = smoothing_multiplier_FL
        self.desired_contact_states[:, 1] = smoothing_multiplier_FR
        self.desired_contact_states[:, 2] = smoothing_multiplier_RL
        self.desired_contact_states[:, 3] = smoothing_multiplier_RR

    # Part 4: Raibert heuristic reward
    def _reward_raibert_heuristic(self):
        cur_footsteps_translated = self.foot_positions_w - self.robot.data.root_pos_w.unsqueeze(1)
        footsteps_in_body_frame = torch.zeros(self.num_envs, 4, 3, device=self.device)
        for i in range(4):
            footsteps_in_body_frame[:, i, :] = math_utils.quat_apply_yaw(
                math_utils.quat_conjugate(self.robot.data.root_quat_w),
                cur_footsteps_translated[:, i, :]
            )

        # nominal positions: [FL, FR, RL, RR]
        desired_stance_width = 0.25
        desired_ys_nom = torch.tensor(
            [desired_stance_width / 2, -desired_stance_width / 2, desired_stance_width / 2, -desired_stance_width / 2], 
            device=self.device
        ).unsqueeze(0)

        desired_stance_length = 0.45
        desired_xs_nom = torch.tensor(
            [desired_stance_length / 2, desired_stance_length / 2, -desired_stance_length / 2, -desired_stance_length / 2], 
            device=self.device
        ).unsqueeze(0)

        # raibert offsets
        phases = torch.abs(1.0 - (self.foot_indices * 2.0)) * 1.0 - 0.5
        frequencies = torch.tensor([3.0], device=self.device)
        x_vel_des = self._commands[:, 0:1]
        yaw_vel_des = self._commands[:, 2:3]
        y_vel_des = yaw_vel_des * desired_stance_length / 2
        desired_ys_offset = phases * y_vel_des * (0.5 / frequencies.unsqueeze(1))
        desired_ys_offset[:, 2:4] *= -1
        desired_xs_offset = phases * x_vel_des * (0.5 / frequencies.unsqueeze(1))

        desired_ys_nom = desired_ys_nom + desired_ys_offset
        desired_xs_nom = desired_xs_nom + desired_xs_offset

        desired_footsteps_body_frame = torch.cat((desired_xs_nom.unsqueeze(2), desired_ys_nom.unsqueeze(2)), dim=2)

        err_raibert_heuristic = torch.abs(desired_footsteps_body_frame - footsteps_in_body_frame[:, :, 0:2])

        reward = torch.sum(torch.square(err_raibert_heuristic), dim=(1, 2))

        return reward

    # Part 6: Feet clearance reward
    def _reward_feet_clearance(self):
        """
        Penalize feet not lifting high enough during swing phase.
        Adapted from IsaacGymEnvs implementation.
        """
        # Get foot heights (z-coordinate in world frame)
        foot_heights = self.foot_positions_w[:, :, 2]
        
        # Target clearance height during swing
        target_height = 0.04  # 4cm clearance
        
        # During swing phase (foot_indices > 0.5), penalize if foot is too low
        # foot_indices ranges from 0 (stance) to 1 (end of swing)
        swing_mask = self.foot_indices > 0.5
        
        # Calculate error: only penalize when in swing and below target height
        clearance_error = torch.where(
            swing_mask,
            torch.clamp(target_height - foot_heights, min=0.0),
            torch.zeros_like(foot_heights)
        )
        
        # Sum across all feet
        reward = torch.sum(torch.square(clearance_error), dim=1)
        
        return reward

    # Part 6: Contact force tracking reward
    def _reward_tracking_contacts_shaped_force(self):
        """
        Reward feet making contact during stance phase.
        Adapted from IsaacGymEnvs implementation.
        """
        # Get contact forces for feet using sensor indices
        foot_forces = self._contact_sensor.data.net_forces_w[:, self._feet_ids_sensor, :]
        
        # Calculate force magnitudes (norm of force vector)
        foot_force_magnitudes = torch.norm(foot_forces, dim=2)
        
        # During stance phase (foot_indices < 0.5), reward high contact forces
        # During swing phase (foot_indices > 0.5), penalize contact forces
        stance_mask = self.foot_indices < 0.5
        
        # Normalize forces (typical stance force ~10-20N per foot)
        normalized_forces = foot_force_magnitudes / 20.0
        
        # Calculate reward: positive during stance, negative during swing
        contact_reward = torch.where(
            stance_mask,
            torch.clamp(normalized_forces, max=1.0),  # Reward stance contact (capped at 1.0)
            -normalized_forces  # Penalize swing contact
        )
        
        # Sum across all feet
        reward = torch.sum(contact_reward, dim=1)
        
        return reward

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            # create markers if necessary for the first time
            if not hasattr(self, "goal_vel_visualizer"):
                # -- goal
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                # -- current
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
            # set their visibility to true
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # get marker location
        # -- base state
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # -- resolve the scales and quaternions
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self._commands[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        # display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # obtain default scale of the marker
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        # arrow-direction
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # convert everything back from base to world frame
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat