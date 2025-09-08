# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR, envs
from time import time
from warnings import WarningMessage
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg

# wrap_to_pi 함수가 없다면 클래스 외부 상단에 추가해주세요.
def wrap_to_pi(angles):
    angles %= 2 * torch.pi
    angles -= 2 * torch.pi * (angles > torch.pi)
    return angles

class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False

        # NEW iter
        self.iteration_counter = 0

        
        # NEW: Drift/Turning curriculum variables
        self.turning_curriculum_stage = 1
        self.reward_step = 0

        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True
    # NEW iter
    # def step(self, actions): # it

    def step(self, actions, it): # it
        # NEW iter
        self.iteration_counter = it
        # print(f"iterationnumber: {it}")

        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        # NEW: Needed for foot swing height reward
        self.gym.refresh_rigid_body_state_tensor(self.sim)


        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self._post_physics_step_callback()

        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations()

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def check_termination(self):
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        
        self._update_drift_curriculum(env_ids)

        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        self._resample_commands(env_ids)

        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        
        self.extras["episode"]["curriculum_stage"] = self.turning_curriculum_stage
        self.extras["episode"]["reward_step"] = self.reward_step

        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
    
    def compute_reward(self):
        self.rew_buf[:] = 0.


        # # --- is_turning 플래그 업데이트 로직 after ---
        # # 1. 목표 각속도(ang_vel_yaw) 명령이 일정 기준치 이상일 때
        # commanded_ang_vel = torch.abs(self.commands[:, 2])
        # is_turning_by_vel = commanded_ang_vel > 0.1

        # # 2. 목표 방향(heading)과 현재 방향의 차이가 일정 기준치 이상일 때
        # # wrap_to_pi는 -pi ~ pi 범위로 각도를 정규화하는 함수 (필요시 구현)
        # heading_error = torch.abs(self.commands[:, 3] - self.root_states[:, 7])
        # is_turning_by_heading = heading_error > 0.2  # 예: 0.2 라디안 (약 11.5도) 이상 차이날 때

        # # 두 조건 중 하나라도 만족하면 '회전 중'으로 간주
        # is_turning = torch.logical_or(is_turning_by_vel, is_turning_by_heading)



        # --- [수정] is_turning 플래그를 커리큘럼 단계에 따라 다르게 계산 ---
        if self.turning_curriculum_stage == 1:
            # 1단계에서는 항상 '주행 구간'으로 간주함 (is_turning = False)
            is_turning = torch.zeros_like(self.reset_buf, dtype=torch.bool)
        else: # self.turning_curriculum_stage == 2
            # 2단계에서는 명령에 따라 '주행/회전 구간'을 동적으로 판별함
            # 1. 목표 각속도(ang_vel_yaw) 명령이 일정 기준치 이상일 때


            is_turning_by_vel = torch.abs(self.commands[:, 2]) > 0.1

            # 2. 목표 방향(heading)과 현재 방향의 차이가 일정 기준치 이상일 때
            is_turning_by_heading = torch.abs(self.commands[:, 3]) > 0.1






            # 두 조건 중 하나라도 만족하면 '회전 중'으로 간주
            is_turning = torch.logical_or(is_turning_by_vel, is_turning_by_heading)





        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            
            if name == 'angular_velocity_w':
                scale = self.reward_scales.get('angular_velocity_w', 0.0) * is_turning.float()
            elif name == 'orientation':
                scale = self.reward_scales.get('orientation', 0.0) * (~is_turning).float()
            else:
                scale = self.reward_scales.get(name, 0.0)

            # --- ERROR FIX ---
            # 문제가 되었던 'if scale == 0:' 부분을 삭제했습니다.
            # scale이 스칼라 값 0이거나, 텐서의 특정 요소가 0일 경우,
            # 아래의 곱셈 연산에서 알아서 해당 환경의 보상이 0이 됩니다.
            
            if self.reward_scales.get(name, 0.0) == 0.0:
                 continue

            rew = self.reward_functions[i]() * scale
            self.rew_buf += rew
            self.episode_sums[name] += rew

        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
    
    def compute_observations(self):
        self.obs_buf = torch.cat((  self.base_lin_vel * self.obs_scales.lin_vel,
                                    self.base_ang_vel  * self.obs_scales.ang_vel,
                                    self.projected_gravity,
                                    self.commands[:, :3] * self.commands_scale,
                                    (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                    self.dof_vel * self.obs_scales.dof_vel,
                                    self.actions
                                    ),dim=-1)
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            self.obs_buf = torch.cat((self.obs_buf, heights), dim=-1)
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    def create_sim(self):
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised.")
        self._create_envs()

    def set_camera(self, position, lookat):
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    def _process_rigid_shape_props(self, props, env_id):
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets,1), device='cpu')
                self.friction_coeffs = friction_buckets[bucket_ids]

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props

    def _process_rigid_body_props(self, props, env_id):
        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.added_mass_range
            props[0].mass += np.random.uniform(rng[0], rng[1])
        return props
    
    def _post_physics_step_callback(self):
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)

        elapsed_time_steps = self.episode_length_buf
        turn_start_time_steps = (self.turn_command_start_time / self.dt).long()
        
        issue_turn_command = (elapsed_time_steps >= turn_start_time_steps).unsqueeze(1)
        no_turn_command_mask = torch.tensor([1, 1, 0, 0], device=self.device, dtype=torch.float)
        
        self.commands[:, :] = torch.where(issue_turn_command, self.current_commands[:, :], self.current_commands[:, :] * no_turn_command_mask)
        
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()

    # def _update_drift_curriculum(self, env_ids):
    #     self.iteration_counter += len(env_ids)
    #     if self.turning_curriculum_stage == 1 and self.iteration_counter > self.cfg.commands.stage_1_iterations * self.num_envs:
    #         self.turning_curriculum_stage = 2
    #         self.reward_step = 0
    #         print(f"********** Switched to Drift Curriculum Stage 2 at step {self.common_step_counter} **********")

    #     if self.turning_curriculum_stage == 2:
    #         mean_reward = torch.mean(self.rew_buf[env_ids])
    #         if mean_reward > self.cfg.commands.reward_threshold:
    #             self.reward_step += 1
    #             if self.reward_step > self.cfg.commands.max_reward_step:
    #                 self.reward_step = self.cfg.commands.max_reward_step

    # NEW: curriculum to change stage 1 => stage 2
    def _update_drift_curriculum(self, env_ids):
        """
        커리큘럼을 업데이트함. reset_idx 함수에서 호출되는 것을 가정함.
        1. Stage 1 -> 2 전환 조건을 확인함.
        2. Stage 2일 경우, 성능에 따라 보상 스텝(reward_step)을 업데이트함.
        """
        # --- 1. Stage 1 -> 2 전환 로직 ---
        # 현재 1단계일 경우에만 전환 조건을 확인함.
        if self.turning_curriculum_stage == 1:
            # 목표 스텝 수 계산: (목표 반복 횟수) * (반복당 스텝 수)
            # self.common_step_counter가 +1씩 증가하는 것을 기준으로 계산함.
            switch_step_count = self.cfg.commands.stage_1_iterations * 24 # TODO: 변경하기 나중에 (24: self.cfg.runner.num_steps_per_env)
            
            # print(f"threshold) : {switch_step_count}")
            # print(f"current : {self.common_step_counter}")
            # 현재 총 스텝 수가 목표 스텝 수를 넘으면 2단계로 전환
            # NEW iter
            # if self.common_step_counter > switch_step_count:
            if self.iteration_counter > self.cfg.commands.stage_1_iterations:
                self.turning_curriculum_stage = 2
                self.reward_step = 0  # 2단계에서 사용할 보상 스텝 카운터를 0으로 초기화
                print(f"********** Switched to Drift Curriculum Stage 2 at step {self.common_step_counter} **********")

        # --- 2. Stage 2 진행 로직 ---
        # 2단계로 전환된 이후부터 이 로직이 실행됨.
        if self.turning_curriculum_stage == 2:
            # 이번에 리셋된 환경들(env_ids)의 평균 보상을 계산
            mean_reward = torch.mean(self.rew_buf[env_ids])
            
            # 평균 보상이 설정된 임계값(reward_threshold)보다 높으면 reward_step을 1 증가시킴
            if mean_reward > self.cfg.commands.reward_threshold:
                self.reward_step += 1
                # reward_step이 최대치를 넘지 않도록 제한
                if self.reward_step > self.cfg.commands.max_reward_step:
                    self.reward_step = self.cfg.commands.max_reward_step


    # def _resample_commands(self, env_ids):
    #     if len(env_ids) == 0:
    #         return

    #     if self.turning_curriculum_stage == 1:
    #         progress = self.iteration_counter / (self.cfg.commands.stage_1_iterations * self.num_envs)
    #         max_vel = self.cfg.commands.max_vel_stage1 * progress
    #         self.current_commands[env_ids, 0] = torch_rand_float(0., max_vel, (len(env_ids), 1), device=self.device).squeeze(1)
    #         self.current_commands[env_ids, 1] = 0.
    #         self.current_commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
    #         self.current_commands[env_ids, 2] *= (torch.rand(len(env_ids), device=self.device) > 0.5).float()
    #         self.turn_command_start_time[env_ids] = 0.0

    #     else:
    #         max_vel = 1.77 + (2.73 / (1.0 + torch.exp(-0.01 * (self.reward_step - 100))))
    #         max_vel = np.clip(max_vel, 1.0, self.cfg.commands.max_vel_stage2)
    #         self.current_commands[env_ids, 0] = torch_rand_float(1.0, max_vel, (len(env_ids), 1), device=self.device).squeeze(1)
    #         self.current_commands[env_ids, 1] = 0.
    #         self.current_commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
            
    #         command_range_steps = 1.0 + min(300, self.reward_step)
    #         self.turn_command_start_time[env_ids] = command_range_steps * self.dt

    #     self.current_commands[env_ids, :2] *= (torch.norm(self.current_commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    # CURRICULUM with only vx
    def _resample_commands(self, env_ids):
        """ 논문 방법론에 따라 커리큘럼 단계에 맞는 명령을 새로 생성함. """
        if len(env_ids) == 0:
            return

        # --- 1단계: 목표 방향(heading) 제어 학습 ---
        if self.turning_curriculum_stage == 1:
            # 1. 올바른 진행률(progress) 계산
            # 현재 진행률(0.0 ~ 1.0)을 총 스텝 수 기준으로 정확하게 계산
            switch_step_count = self.cfg.commands.stage_1_iterations * 24 # TODO: 변경하기 나중에 (24: self.cfg.runner.num_steps_per_env)
            # NEW iter
            # progress = self.common_step_counter / switch_step_count
            progress = self.iteration_counter / self.cfg.commands.stage_1_iterations
            # print(f"progress: {progress}")

            # 2. 속도(velocity) 커리큘럼
            # 진행률에 따라 최대 목표 속도를 0부터 점진적으로 증가시킴.
            max_vel = self.cfg.commands.max_vel_stage1 * torch.clip(torch.tensor(progress, device=self.device, dtype=torch.float32), 0.0, 1.0)

            # 3. 회전(yaw) 커리큘럼 (핵심 수정 사항)
            # 진행률에 따라 최대 목표 회전 각도를 0도부터 135도까지 점진적으로 증가시킴.
            max_turn_angle = 2.35 * progress  # 2.35 rad = 135 degrees

            # 4. 명령 생성: 선속도(x)와 목표 방향(heading)
            self.current_commands[env_ids, 0] = torch.rand(len(env_ids), device=self.device) * max_vel
            self.current_commands[env_ids, 1] = 0.  # 측면(y) 속도는 0
            self.current_commands[env_ids, 2] = 0.  # 각속도(yaw)는 0
            
            # 현재 로봇 방향 기준으로 점진적으로 증가된 최대 각도 내에서 무작위 목표 방향 설정
            random_turn = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * max_turn_angle
            self.current_commands[env_ids, 3] = self.root_states[env_ids, 7] + random_turn
            
            self.turn_command_start_time[env_ids] = 0.0
            

            vx_cmd = self.current_commands[env_ids, 0]
            imsi = torch.rand(len(env_ids), device=self.device)
            yaw_cmd = self.current_commands[env_ids, 3]
            # if vx_cmd[0] > 0.2:
            # print(f"vx command rand: {imsi}")
            # print(f"vx command max_vel: {max_vel}")
            # print(f"yaw command: {yaw_cmd}")
            # print(f"vx_cmd command: {vx_cmd}")
        
        # --- 2단계: 목표 각속도(ang_vel_yaw) 제어 학습 (드리프트) ---
        else: # self.turning_curriculum_stage == 2
            # 성능(reward_step)에 따라 최대 속도를 동적으로 조절 (Sigmoid 함수)
            reward_step_tensor = torch.tensor(self.reward_step, device=self.device, dtype=torch.float32)
            max_vel_unclipped = 1.77 + (2.73 / (1.0 + torch.exp(-0.01 * (reward_step_tensor - 100))))
            max_vel = torch.clip(max_vel_unclipped, self.cfg.commands.max_vel_stage1, self.cfg.commands.max_vel_stage2)

            # 명령 생성: 선속도(x)와 각속도(yaw)
            self.current_commands[env_ids, 0] = (torch.rand(len(env_ids), device=self.device) * (max_vel - 1.0)) + 1.0
            self.current_commands[env_ids, 1] = 0.  # 측면(y) 속도는 0
            self.current_commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
            self.current_commands[env_ids, 3] = 0. # 목표 방향(heading)은 0

            # 명령 생성: 선속도(x)와 각속도(yaw)
            command_range_steps = 1.0 + min(300, self.reward_step)
            self.turn_command_start_time[env_ids] = command_range_steps * self.dt

        # NEW command for play.py, we manually setting command
        # self.current_commands[env_ids, 0] = 1.0
        # self.current_commands[env_ids, 1] = 0.  # 측면(y) 속도는 0
        # self.current_commands[env_ids, 2] = 0.  # 각속도(yaw)는 0
        # self.current_commands[env_ids, 3] = 2.0

        # --- 공통 로직: 저속 명령 필터링 (데드존) ---
        self.current_commands[env_ids, :2] *= (torch.norm(self.current_commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)



    # CURRICULUM with vx, yaw
    # def _resample_commands(self, env_ids):
    #     """ 논문 방법론에 따라 커리큘럼 단계에 맞는 명령을 새로 생성함. """
    #     if len(env_ids) == 0:
    #         return

    #     # --- 1단계: 목표 방향(heading) 제어 학습 ---
    #     if self.turning_curriculum_stage == 1:
    #         # 1. 올바른 진행률(progress) 계산
    #         # 현재 진행률(0.0 ~ 1.0)을 총 스텝 수 기준으로 정확하게 계산
    #         switch_step_count = self.cfg.commands.stage_1_iterations * 24 # TODO: 변경하기 나중에 (24: self.cfg.runner.num_steps_per_env)
    #         # NEW iter
    #         # progress = self.common_step_counter / switch_step_count
    #         progress = self.iteration_counter / self.cfg.commands.stage_1_iterations
    #         # print(f"progress: {progress}")
    #         max_vel = self.cfg.commands.max_vel_stage1 * torch.clip(torch.tensor(progress, device=self.device, dtype=torch.float32), 0.0, 1.0)
            
    #         # 명령 생성: 선속도(x)와 목표 방향(heading)
    #         self.current_commands[env_ids, 0] = torch.rand(len(env_ids), device=self.device) * max_vel
    #         self.current_commands[env_ids, 1] = 0.  # 측면(y) 속도는 0
    #         self.current_commands[env_ids, 2] = 0.  # 각속도(yaw)는 0
            
    #         # 목표 방향(heading)을 현재 방향 기준으로 -135도 ~ +135도 사이에서 무작위로 지정
    #         max_turn_angle = 2.35  # 135 degrees in radians
    #         random_turn = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * max_turn_angle
    #         self.current_commands[env_ids, 3] = self.root_states[env_ids, 7] + random_turn

    #         vx_cmd = self.current_commands[env_ids, 0]
    #         imsi = torch.rand(len(env_ids), device=self.device)
    #         yaw_cmd = self.current_commands[env_ids, 3]
    #         # if vx_cmd[0] > 0.2:
    #         # print(f"vx command rand: {imsi}")
    #         # print(f"vx command max_vel: {max_vel}")
    #         # print(f"yaw command: {yaw_cmd}")
    #         # print(f"vx_cmd command: {vx_cmd}")
    #         self.turn_command_start_time[env_ids] = 0.0
        
    #     # --- 2단계: 목표 각속도(ang_vel_yaw) 제어 학습 (드리프트) ---
    #     else: # self.turning_curriculum_stage == 2
    #         # 성능(reward_step)에 따라 최대 속도를 동적으로 조절 (Sigmoid 함수)
    #         reward_step_tensor = torch.tensor(self.reward_step, device=self.device, dtype=torch.float32)
    #         max_vel_unclipped = 1.77 + (2.73 / (1.0 + torch.exp(-0.01 * (reward_step_tensor - 100))))
    #         max_vel = torch.clip(max_vel_unclipped, self.cfg.commands.max_vel_stage1, self.cfg.commands.max_vel_stage2)

    #         # 명령 생성: 선속도(x)와 각속도(yaw)
    #         self.current_commands[env_ids, 0] = (torch.rand(len(env_ids), device=self.device) * (max_vel - 1.0)) + 1.0
    #         self.current_commands[env_ids, 1] = 0.  # 측면(y) 속도는 0
    #         self.current_commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
    #         self.current_commands[env_ids, 3] = 0. # 목표 방향(heading)은 0

    #         # 명령 생성: 선속도(x)와 각속도(yaw)
    #         command_range_steps = 1.0 + min(300, self.reward_step)
    #         self.turn_command_start_time[env_ids] = command_range_steps * self.dt

    #     # NEW command for play.py, we manually setting command
    #     # self.current_commands[env_ids, 0] = 0.0
    #     # self.current_commands[env_ids, 1] = 0.  # 측면(y) 속도는 0
    #     # self.current_commands[env_ids, 2] = 0.  # 각속도(yaw)는 0
    #     # self.current_commands[env_ids, 3] = 1.2

    #     # --- 공통 로직: 저속 명령 필터링 (데드존) ---
    #     self.current_commands[env_ids, :2] *= (torch.norm(self.current_commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)



    def _compute_torques(self, actions):
        actions_scaled = actions * self.cfg.control.action_scale
        control_type = self.cfg.control.control_type
        if control_type=="P":
            torques = self.p_gains*(actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains*self.dof_vel
        elif control_type=="V":
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _reset_root_states(self, env_ids):
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device)
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device)
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _push_robots(self):
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device)
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _update_terrain_curriculum(self, env_ids):
        if not self.init_done:
            return
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.terrain.env_length / 2
        move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0))
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
    
    def update_command_curriculum(self, env_ids):
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)

    def _get_noise_scale_vec(self, cfg):
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.
        noise_vec[12:24] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[24:36] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[36:48] = 0.
        if self.cfg.terrain.measure_heights:
            noise_vec[48:235] = noise_scales.height_measurements* noise_level * self.obs_scales.height_measurements
        return noise_vec

    def _init_buffers(self):
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        # NEW: Acquire rigid body state tensor for foot height reward
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)


        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)
        # NEW: Wrap rigid body state tensor
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(self.num_envs, -1, 13)


        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,)
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        
        self.turn_command_start_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.current_commands = torch.zeros_like(self.commands)
        
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.measured_heights = 0

        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

    def _prepare_reward_function(self):
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)
    
    def _create_heightfield(self):
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows 
        hf_params.transform.p.x = -self.terrain.cfg.border_size 
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution
        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)   
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_envs(self):
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)
        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity
        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])
        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])
        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])
        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])
        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def _get_env_origins(self):
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose) 

    def _init_height_points(self):
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)
        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_heights(self, env_ids=None):
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)
        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)
        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    #------------ reward functions----------------
    def _reward_yaw(self):
        q = self.base_quat
        yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3]))
        target_yaw = self.commands[:, 3]
        yaw_error = torch.square(wrap_to_pi(target_yaw - yaw))
        return torch.exp(-2.5 * yaw_error)

    def _reward_angular_velocity_w(self):
        ang_vel_z = torch.abs(self.base_ang_vel[:, 2])
        return 3.0 - 12.0 * torch.exp(-0.5 * ang_vel_z)
    
    # NEW reward: optioanl reward in paper
    def _reward_foot_clearance(self):

        """
        논문 수식: r_cl,i = k_cl * (foot_pz,i - foot_pz^thres)^2
        발이 공중에 떠 있을 때 (swing phase), 목표 높이에 도달하도록 유도하는 페널티입니다.
        발이 땅에 닿아있을 때는 페널티를 적용하지 않습니다.
        """
        """
        [수정된 버전]
        발이 공중에 떠 있을 때 (swing phase), 목표 높이에 도달하도록 유도하는 페널티입니다.
        __init__이나 _post_physics_step 수정 없이 이 함수 내에서 직접 발 위치를 계산합니다.
        """
        # 1. rigid_body_states에서 직접 발의 z축 높이를 계산합니다.
        #    self.rigid_body_states[:, self.feet_indices, 2]는
        #    모든 환경에 대해( : ), 발에 해당하는 인덱스(self.feet_indices)의 z값(2)을 가져옵니다.
        foot_height = self.rigid_body_states[:, self.feet_indices, 2]

        # 2. 이후 로직은 동일합니다.
        is_swing_foot = self.contact_forces[:, self.feet_indices, 2] < 1.
        target_height = self.cfg.rewards.foot_clearance_target
        
        error = torch.square(foot_height - target_height)
        penalty = torch.sum(error * is_swing_foot, dim=1)
        
        # print(f"foot_height: {foot_height}")
        # print(f"target_height: {target_height}")
        
        return penalty
    
    # NEW : add additional reward in paper
    def _reward_base_stability(self):
        """
        논문 수식: r_base = k_base * V_z^2
        로봇 몸통(base)의 z축 방향 속도(수직 움직임)에 대한 페널티입니다.
        몸통이 위아래로 흔들리는 것을 줄여 안정성을 높입니다.
        """
        # 몸통의 z축 선속도(V_z)를 제곱하여 페널티 계산
        return torch.square(self.base_lin_vel[:, 2])
    
    # NEW: Optional reward to penalize excessively high foot swings
    # def _reward_foot_swing_height(self):
    #     # Penalize feet swinging too high relative to the base
    #     foot_positions = self.rigid_body_states[:, self.feet_indices, 0:3]
    #     base_pos = self.root_states[:, 0:3]
    #     relative_foot_pos_z = foot_positions[..., 2] - base_pos.unsqueeze(1)[..., 2]
        
    #     # Penalize only when feet are in the air
    #     contact = self.contact_forces[:, self.feet_indices, 2] > 1.
    #     in_air = ~contact

    #     # Threshold, e.g., 0.15m above the base
    #     height_threshold = self.cfg.rewards.foot_height_threshold 
    #     overswing = torch.clamp(relative_foot_pos_z - height_threshold, min=0.0)
        
    #     # Apply penalty only to feet in the air
    #     penalty = torch.sum(overswing * in_air, dim=1)
    #     return penalty

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])
    
    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
    
    def _reward_orientation(self):
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
        return torch.square(base_height - self.cfg.rewards.base_height_target)
    
    def _reward_torques(self):
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_collision(self):
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_termination(self):
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.)
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
    # NEW: modify linear velocity reward
    def _reward_linear_velocity(self):
        """
            로봇의 몸통(base) 선속도가 명령(command)을 잘 따르도록 하는 보상입니다.
        속도 오차의 제곱에 음수를 취한 값의 지수 함수를 사용하여,
        오차가 0에 가까울수록 보상이 1에 수렴하고 오차가 커질수록 0에 수렴합니다.
        """
        # x, y 방향의 속도 오차 제곱 계산
        error_x = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        error_y = torch.square(self.commands[:, 1] - self.base_lin_vel[:, 1])

        # 수식에 따라 지수 함수 적용
        # k_v는 config 파일에서 곱해지므로 여기서는 exp(...) 부분만 계산합니다.
        return torch.exp(-(error_x + error_y))
    def _reward_tracking_ang_vel(self):
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)


    # New: 논문의 함수 구현 (TODO 수정 필요)
    # def _reward_feet_air_time(self):
    #     # 1. 이 함수는 논문의 Foot Airtime 보상 로직을 구현합니다.
    #     # 핵심 아이디어: 목표 체공 시간(0.2초)을 달성하도록 장려하고, 최대 체공 시간(0.25초)을 초과하면 페널티를 부과합니다.

    #     contact = self.contact_forces[:, self.feet_indices, 2] > 1.
    #     contact_filt = torch.logical_or(contact, self.last_contacts)
    #     self.last_contacts = contact

    #     # 2. 보상 계산: 발이 땅에 다시 닿는 순간(touchdown)에 보상을 계산합니다.
    #     first_contact = (self.feet_air_time > 0.) * contact_filt
        
    #     # 2a. 긍정적 보상: 목표 체공 시간(target_air_time)에 가까울수록 높은 보상을 받습니다.
    #     # 논문의 상수를 바탕으로 목표 체공 시간을 0.2초로 설정합니다.
    #     target_air_time = 0.2
    #     air_time_error = torch.abs(self.feet_air_time - target_air_time)
    #     # 에러가 작을수록 보상이 1에 가까워집니다.
    #     rew_airTime_positive = torch.exp(-5.0 * air_time_error) * first_contact

    #     # 2b. 부정적 보상 (페널티): 최대 체공 시간(0.25초)을 초과하면 페널티를 받습니다.
    #     # 이 페널티는 체공 시간이 0.25초를 넘는 동안 매 스텝 적용되어, 길게 점프하는 행동을 억제합니다.
    #     exceeded_air_time = (self.feet_air_time - 0.25).clip(min=0.0)
    #     rew_airTime_negative = -2.0 * exceeded_air_time * (~contact) # 페널티 강도 -2.0 적용

    #     # 3. 체공 시간 타이머 업데이트
    #     self.feet_air_time += self.dt
    #     # 발이 땅에 닿으면 타이머를 리셋합니다.
    #     self.feet_air_time *= ~contact_filt

    #     # 4. 최종 보상 계산: 각 발의 긍정적 보상과 부정적 보상을 합산합니다.
    #     total_reward = torch.sum(rew_airTime_positive + rew_airTime_negative, dim=1)

    #     # 5. 활성화 조건: 로봇이 움직이라는 명령을 받았을 때만 이 보상을 활성화합니다.
    #     forward_command_active = torch.abs(self.commands[:, 0]) > 0.1
    #     is_turning_by_vel = torch.abs(self.commands[:, 2]) > 0.1
    #     heading_error = torch.abs(wrap_to_pi(self.commands[:, 3] - self.root_states[:, 7]))
    #     is_turning_by_heading = heading_error > 0.1
    #     turn_command_active = torch.logical_or(is_turning_by_vel, is_turning_by_heading)
    #     is_active = torch.logical_or(forward_command_active, turn_command_active)
        
    #     return total_reward * is_active.float()


    # New: 기존 코드에서는 전진 명령시에만 활성화, 우린 시나리오에 맞게 회전 관련 명령들에도 모두 활성화
    def _reward_feet_air_time(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1)

        # New add for turn
        # 1) vx vy 합쳐서 0.1보다 큰지
        forward_command_active = torch.norm(self.commands[:, :2], dim=1) > 0.1
        # 2) 회전 명령 조건은 heading angle & angular vel rate 둘 다
        is_turning_by_vel = torch.abs(self.commands[:, 2]) > 0.1
        # 목표 방향(heading)과 현재 방향의 차이가 0.1 라디안(약 5.7도)보다 큰 경우 (주로 Stage 1)
        heading_error = torch.abs(wrap_to_pi(self.commands[:, 3] - self.root_states[:, 7]))
        is_turning_by_heading = heading_error > 0.1
        turn_command_active = torch.logical_or(is_turning_by_vel, is_turning_by_heading)
        # 4. 최종 조건: 전진 명령 '또는' 회전 명령이 활성화되었는지 확인 (OR로)
        is_active = torch.logical_or(forward_command_active, turn_command_active)

  
        # 5. 최종 조건을 보상에 적용
        rew_airTime *= is_active.float()
        # rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1
        self.feet_air_time *= ~contact_filt
        return rew_airTime



    # def _reward_feet_air_time(self):
        # """
        # [최종 자립형 버전]
        # __init__ 수정 없이, 함수 내에서 모든 것을 처리하는 Foot Airtime 보상 함수.
        # 로봇에게 움직임 명령이 주어졌을 때만 활성화됩니다.
        # """
        # # 1. 함수 최초 실행 시 타이머 변수 자동 초기화
        # if not hasattr(self, 'stance_time'):
        #     self.num_feet = len(self.feet_indices)
        #     self.stance_time = torch.zeros(self.num_envs, self.num_feet, device=self.device, dtype=torch.float)
        #     self.air_time = torch.zeros(self.num_envs, self.num_feet, device=self.device, dtype=torch.float)

        # # 2. 각 발의 접촉 상태 확인 (True: 접촉 중, False: 공중)
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        
        # # 3. 타이머 업데이트
        # # - 접촉 중인 발: stance_time 증가, air_time 초기화
        # self.stance_time[contact] += self.dt
        # self.air_time[contact] = 0.
        # # - 공중에 떠 있는 발: air_time 증가, stance_time 초기화
        # self.air_time[~contact] += self.dt
        # self.stance_time[~contact] = 0.

        # # 4. 보상 계산 조건 (게이트): 연속 접지 시간이 0.25초 미만일 때만 True
        # gate_condition = self.stance_time < 0.25

        # # 5. 기본 보상값 계산: max(T_s,i, T_a,i, 0.2)
        # base_reward_val = torch.maximum(torch.maximum(self.stance_time, self.air_time), 
        #                                 0.2 * torch.ones_like(self.stance_time))
        
        # # 조건(게이트)을 통과한 발에 대해서만 보상 적용
        # reward_per_foot = base_reward_val * gate_condition
        
        # # 각 환경(로봇)별로 모든 발의 보상을 합산
        # reward_sum = torch.sum(reward_per_foot, dim=1)

        # # 6. 활성화 조건: 로봇이 움직이라는 명령을 받았을 때만 이 보상을 활성화합니다.
        # forward_command_active = torch.abs(self.commands[:, 0]) > 0.1
        
        # # 회전 명령 확인 (각속도 또는 헤딩 목표)
        # is_turning_by_vel = torch.abs(self.commands[:, 2]) > 0.1
        # target_yaw = self.commands[:, 3]
        # # robot_yaw = torch.atan2(2 * (self.base_quat[:, 0] * self.base_quat[:, 3] + self.base_quat[:, 1] * self.base_quat[:, 2]), 1 - 2 * (self.base_quat[:, 2]**2 + self.base_quat[:, 3]**2))
        # # heading_error = torch.abs(wrap_to_pi(target_yaw - robot_yaw))
        # is_turning_by_heading = torch.abs(self.commands[:, 3]) > 0.1
        # turn_command_active = torch.logical_or(is_turning_by_vel, is_turning_by_heading)
        
        # # 전진 또는 회전 명령이 있을 때 활성화
        # is_active = torch.logical_or(forward_command_active, turn_command_active)
        
        # # 최종 보상: 활성화된 환경에 대해서만 보상 적용
        # final_reward = reward_sum * is_active

        # return final_reward
    
    def _reward_stumble(self):
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)
        
    def _reward_stand_still(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (torch.norm(self.commands[:, :2], dim=1) < 0.1)

    def _reward_feet_contact_forces(self):
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)