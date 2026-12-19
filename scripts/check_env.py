import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3.common.env_checker import check_env
from envs.balancing_bot_env import BalancingBotEnv

env = BalancingBotEnv()
check_env(env, warn=True)
print("Environment passed all Gymnasium & SB3 checks!")

