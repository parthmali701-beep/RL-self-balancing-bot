import os
import sys
import time
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3 import PPO
from envs.balancing_bot_env import BalancingBotEnv

env = BalancingBotEnv(render_mode="human", max_steps=2000)
model = PPO.load("models/ppo_balancing_bot_robust")

obs, _ = env.reset()
try:
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        time.sleep(0.02)  # 50 Hz real-time playback

        if terminated or truncated:
            obs, _ = env.reset()
except KeyboardInterrupt:
    pass
finally:
    env.close()

