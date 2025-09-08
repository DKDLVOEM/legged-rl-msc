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

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class GO1RoughCfg( LeggedRobotCfg ):
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    # NEW: for flat terrain    
    class env( LeggedRobotCfg.env ):
        num_observations = 48
    class terrain( LeggedRobotCfg.terrain ):
        mesh_type = 'plane'
        measure_heights = False


    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 20.}  # [N*m/rad]
        damping = {'joint': 0.5}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go1/urdf/go1.urdf'
        name = "go1"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
  
    class rewards( LeggedRobotCfg.rewards ):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.25
        foot_height_threshold = 0.0 # 발이 몸통보다 cm 이상 올라가면 페널티
        class scales( LeggedRobotCfg.rewards.scales ):
            # NEW: for drift
            # torques = -0.0001
            dof_pos_limits = -10.0


            # NEW: for drift
            # NEW: Drift Reward Scales
            # 논문에서는 k_w를 다른 보상보다 높게 설정하라고 강조
            
            # 기존 보상 스케일 조절 (선택 사항)
            tracking_ang_vel = 0.0  # heading error로 yaw를 제어하므로 기존 ang_vel 추종은 꺼도 됨


            # --- 드리프트 관련 보상 ---
            angular_velocity_w = 3.0    # 드리프트 유도 핵심 보상 (가장 중요)
            # angular_velocity_w = 1.0    # 드리프트 유도 핵심 보상 (가장 중요)
            # tracking_lin_vel = 2.0      # 전진 속도 추종 보상 (균형 맞추기)
            # yaw = 4.5                   # 목표 방향 추종 보상
            # tracking_lin_vel = 2.0      # (원럐 코뜨) 전진 속도 추종 보상 (균형 맞추기)
            linear_velocity = 2.0      # 전진 속도 추종 보상 (균형 맞추기)
            yaw = 4.5                   # 목표 방향 추종 보상
            # yaw = 9.0                   # 목표 방향 추종 보상 ###

            # NEW: drift additional reward in paper
            foot_clearance = -50.0
            base_stability =  -10.0
            
            # --- 행동 품질(Quality) 관련 보상 ---
            # feet_air_time = 0.5         # << 중요: 값을 많이 낮춰서 이상한 걸음걸이 방지
            # feet_air_time = 1.0         # << 중요: 값을 많이 낮춰서 이상한 걸음걸이 방지 ### 2.0 too high
            feet_air_time = 1.0         # << 중요: 값을 많이 낮춰서 이상한 걸음걸이 방지 ### 2.0 too high
            action_rate = -0.02         # << 중요: 값을 약간 높여서(음수이므로 절대값) 부드러운 움직임 유도
            # foot_swing_height = -2.0    # << 중요: 새로 추가된 보상. 활성화하여 다리가 높이 들리는 것을 직접적으로 방지
            
            # --- 안정성 관련 보상 ---
            orientation = -100.0          # 회전 중에는 자동으로 비활성화됨
            torques = -0.0001
            collision = -1.0
        foot_clearance_target = 0.12 ###

    # NEW: for drift
    class commands( LeggedRobotCfg.commands ):
        curriculum = True # 커리큘럼 활성화
        max_curriculum = 4.5
        
        # NEW: Drift Curriculum Parameters


        # DELETE
        # stage_1_iterations = 400  # 400*4096 steps 후에 2단계로 전환
        # # 논문을 가깝게 재현: stage_1_iterations 값을 400 ~ 500 사이로 설정하는 것이 적절함.
        # # 40,000,000 / (4096 * 24) ≈ 407 이므로, 약 400~500회 반복이면 논문과 유사한 시점에 Stage 2로 전환됨. 
        # # 24 (?):  PPO 알고리즘의 하이퍼파라미터로, 정확한 명칭은 num_steps_per_env
        # # 의미: PPO는 정책을 한 번 업데이트하기 위해 각 병렬 환경에서 데이터를 수집함. num_steps_per_env = 24는 정책을 한 번 업데이트하기 전에, 각각의 환경(4096개)이 24스텝씩 시뮬레이션을 진행해야 한다는 의미임.

        stage_1_iterations = 2000  # 이 라인으로 교체 (4천만 스텝)

        max_vel_stage1 = 2.5
        max_vel_stage2 = 4.5
        reward_threshold = 4.75    # 이 보상 점수를 넘어야 reward_step 증가
        max_reward_step = 300      # reward_step의 최대값

        ranges = LeggedRobotCfg.commands.ranges
        ranges.lin_vel_x = [-1.0, 1.0]
        ranges.lin_vel_y = [-0.0, 0.0]  # 드리프트 시 옆걸음은 사용 안함
        ranges.ang_vel_yaw = [-3.0, 3.0] # 높은 각속도 명령 허용
        ranges.heading = [-3.14, 3.14]


class GO1RoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'rough_go1'

  