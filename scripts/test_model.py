import time
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("assets/balancing_bot.xml")
data = mujoco.MjData(model)

# Give it a tiny initial tilt (about 3 degrees) so it doesn't stay perfectly balanced at 0.000
data.qpos[3:7] = [0.9996, 0.0, 0.026, 0.0]  # quaternion (w, x, y, z)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()

        # Keep simulation running at real-time speed
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

