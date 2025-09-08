# record.py (최종 수정본)

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
import torch
import os
import time
import subprocess

# 이미 녹화한 체크포인트를 추적하기 위한 집합
recorded_checkpoints = set()

def record_video_for_checkpoint(args, run_path, checkpoint_name):
    """지정된 체크포인트로 짧은 비디오를 녹화하는 함수"""
    iteration = int(checkpoint_name.replace("model_", "").replace(".pt", ""))
    print(f"--- Found new checkpoint: {checkpoint_name}. Preparing to record video. ---")

    # 1. 환경 설정
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = 1
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = 1
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    
    args.load_run = run_path.split('/')[-1]
    args.checkpoint = iteration
    args.headless = False

    # 2. 환경 및 정책 불러오기
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    ppo_runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    
    # 3. 프레임 저장 경로 설정
    video_dir = os.path.join(run_path, "videos")
    os.makedirs(video_dir, exist_ok=True)
    frames_dir = os.path.join(video_dir, f"iteration_{iteration}")
    os.makedirs(frames_dir, exist_ok=True)

    obs = env.get_observations()
    record_steps = 250

    # 4. 시뮬레이션 및 프레임 저장 루프
# 4. 시뮬레이션 및 프레임 저장 루프
    for i in range(record_steps):
        actions = policy(obs.detach())
        # --- [수정] step 함수에 현재 iteration 번호를 함께 전달 ---
        obs, _, _, _, _ = env.step(actions.detach(), iteration)
        # --- 수정 끝 ---
        filename = os.path.join(frames_dir, f"frame_{i:05d}.png")
        env.gym.write_viewer_image_to_file(env.viewer, filename)

    print(f"--- Finished saving {record_steps} frames. ---")
    env.close()

    # 5. FFmpeg를 사용하여 이미지들을 영상으로 변환
    video_path = os.path.join(video_dir, f"video_{iteration}.mp4")
    ffmpeg_command = [
        'ffmpeg', '-y', '-r', '50', '-i', f'{frames_dir}/frame_%05d.png',
        '-vcodec', 'libx24', '-pix_fmt', 'yuv420p', video_path
    ]
    
    print(f"--- Stitching frames into video: {video_path} ---")
    subprocess.run(ffmpeg_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    for f in os.listdir(frames_dir):
        os.remove(os.path.join(frames_dir, f))
    os.rmdir(frames_dir)

    print(f"--- Video creation complete. ---")


def monitor_and_record(args):
    """로그 디렉토리를 감시하며 새 체크포인트가 생길 때마다 녹화 함수를 호출"""
    
    # 자동으로 최신 훈련 폴더 찾기
    experiment_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', args.experiment_name)
    print(f"Searching for the latest run in: {experiment_path}")
    
    # 훈련 시작을 잠시 대기
    time.sleep(5) 
    
    try:
        all_runs = [d for d in os.listdir(experiment_path) if os.path.isdir(os.path.join(experiment_path, d))]
        if not all_runs:
            print(f"Error: No training runs found in {experiment_path}.")
            return
        all_runs.sort(key=lambda d: os.path.getctime(os.path.join(experiment_path, d)))
        latest_run_name = all_runs[-1]
        log_path = os.path.join(experiment_path, latest_run_name)
        print(f"Monitoring latest run directory: {log_path}")
    except FileNotFoundError:
        print(f"Error: Experiment directory not found: {experiment_path}")
        return

    while True:
        try:
            all_checkpoints = [f for f in os.listdir(log_path) if f.startswith('model_') and f.endswith('.pt')]
            new_checkpoints = [cp for cp in all_checkpoints if cp not in recorded_checkpoints]

            if new_checkpoints:
                new_checkpoints.sort(key=lambda x: int(x.replace("model_", "").replace(".pt", "")))
                latest_checkpoint = new_checkpoints[-1]
                
                # args 객체에 run_name을 설정하여 전달
                args.load_run = latest_run_name
                record_video_for_checkpoint(args, log_path, latest_checkpoint)
                recorded_checkpoints.add(latest_checkpoint)

            print(f"Waiting... ({len(recorded_checkpoints)} videos recorded so far). Checking again in 60 seconds.")
            time.sleep(60)

        except KeyboardInterrupt:
            print("\nStopping monitor.")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            time.sleep(60)

if __name__ == '__main__':
    # --- [수정] 불완전한 RecordArgs 대신 원본 args 객체를 사용 ---
    # 1. get_args()로 모든 인자가 포함된 완전한 args 객체를 불러옴
    args = get_args()
    
    # 2. train_cfg에서 experiment_name을 가져와서 args 객체에 추가
    _, train_cfg = task_registry.get_cfgs(name=args.task)
    args.experiment_name = train_cfg.runner.experiment_name

    # 3. 완전한 args 객체를 그대로 전달
    monitor_and_record(args)
    # --- 수정 끝 ---