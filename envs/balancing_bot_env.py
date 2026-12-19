import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class BalancingBotEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, max_steps=1000, domain_randomization=False, push_disturbances=False):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.domain_randomization = domain_randomization
        self.push_disturbances = push_disturbances
        self.frame_skip = 4  # 4 * 0.005s = 0.02s per RL step (50 Hz)

        xml_path = os.path.join(os.path.dirname(__file__), "..", "assets", "balancing_bot.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.chassis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")

        # Save default physics values for domain randomization
        self._default_mass = self.model.body_mass.copy()
        self._default_friction = self.model.geom_friction.copy()

        # Action space: [left_motor_torque, right_motor_torque] normalized in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation space: [pitch, pitch_dot, x_pos, x_vel, yaw, yaw_dot]
        high = np.array([np.pi, 20.0, 10.0, 10.0, np.pi, 20.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.step_count = 0
        self.viewer = None
        self.renderer = None

    def _get_pitch_and_yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        # Pitch (rotation around Y-axis)
        sinp = 2.0 * (w * y - z * x)
        pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
        # Yaw (rotation around Z-axis)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        return pitch, yaw

    def _get_obs(self):
        pitch, yaw = self._get_pitch_and_yaw()
        x_pos = self.data.qpos[0]
        x_vel = self.data.qvel[0]
        pitch_dot = self.data.qvel[4]
        yaw_dot = self.data.qvel[5]
        return np.array([pitch, pitch_dot, x_pos, x_vel, yaw, yaw_dot], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0

        # Optional domain randomization (mass & floor friction)
        if self.domain_randomization:
            self.model.body_mass[:] = self._default_mass * self.np_random.uniform(
                0.85, 1.15, size=self._default_mass.shape
            )
            self.model.geom_friction[:] = self._default_friction * self.np_random.uniform(
                0.7, 1.3, size=self._default_friction.shape
            )

        # Start with a small random pitch tilt (-6 to +6 degrees)
        init_pitch = self.np_random.uniform(np.deg2rad(-6.0), np.deg2rad(6.0))
        self.data.qpos[3:7] = [np.cos(init_pitch / 2.0), 0.0, np.sin(init_pitch / 2.0), 0.0]

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.data.ctrl[:] = action

        # Apply a random horizontal push (5 to 18 N) for 1 control step (~0.02s)
        # Only clear/apply xfrc_applied when push_disturbances is enabled so viewer mouse pushes work
        if self.push_disturbances:
            self.data.xfrc_applied[self.chassis_id, :] = 0.0
            if self.np_random.random() < 0.015:
                push_force = self.np_random.choice([-1.0, 1.0]) * self.np_random.uniform(5.0, 18.0)
                self.data.xfrc_applied[self.chassis_id, 0] = push_force

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()
        pitch, pitch_dot, x_pos, x_vel, yaw, yaw_dot = obs

        # Dense reward: stay upright, stay near x=0, avoid spinning, save energy
        reward = (
            1.0
            - 2.0 * (pitch ** 2)
            - 0.1 * (pitch_dot ** 2)
            - 0.1 * (x_pos ** 2)
            - 0.1 * (yaw_dot ** 2)
            - 0.01 * float(np.sum(action ** 2))
        )

        # Terminate if robot falls past 60 degrees or drifts 5m away
        terminated = bool(abs(pitch) > np.deg2rad(60.0) or abs(x_pos) > 5.0)
        truncated = bool(self.step_count >= self.max_steps)

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, {}

    def render(self):
        if self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            self.renderer.update_scene(self.data)
            return self.renderer.render()
        elif self.render_mode == "human":
            if self.viewer is None:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

