import os

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

os.makedirs("models", exist_ok=True)
os.makedirs("tensorboard_logs", exist_ok=True)

env = gym.make("CarRacing-v3", continuous=True, render_mode="rgb_array")
env = Monitor(env)

model = PPO(
    "CnnPolicy",
    env,
    verbose=1,
    tensorboard_log="tensorboard_logs",
    device="cuda",
)

model.learn(
    total_timesteps=100000,
    tb_log_name="ppo_run",
    progress_bar=True,
)

model.save("models/car_agent")
env.close()

print("training is done")