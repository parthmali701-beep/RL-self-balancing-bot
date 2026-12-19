import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from envs.balancing_bot_env import BalancingBotEnv


def main():
    env = make_vec_env(
        BalancingBotEnv,
        n_envs=4,
        seed=42,
        env_kwargs={"domain_randomization": True, "push_disturbances": True},
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./logs/",
    )

    print("Starting robust PPO training (with domain randomization & push disturbances)...")
    try:
        model.learn(total_timesteps=350_000, tb_log_name="ppo_balancing_v2_robust")
    except KeyboardInterrupt:
        print("\nTraining interrupted early. Saving current model...")
    finally:
        os.makedirs("models", exist_ok=True)
        model.save("models/ppo_balancing_bot_robust")
        print("Model saved to models/ppo_balancing_bot_robust.zip")
        env.close()


if __name__ == "__main__":
    main()

