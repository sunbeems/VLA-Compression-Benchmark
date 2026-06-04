"""验证假设 B: 删掉 DeltaActions 后, 模型输出是 EEF-delta, 用原版 OSC_POSE 控制器应能抓取。"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import collections
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from openpi_client import websocket_client_policy as wcp

PROMPT = "Pick up the object"
HORIZON = 150
NUM_WAIT = 50
DUMMY = [0, 0, 0, 0, 0, 0, -1]
N_EP = 3

policy = wcp.WebsocketClientPolicy(host='0.0.0.0', port=8000, api_key=None)
cc = load_composite_controller_config("robosuite/controllers/config/robots/default_ur5e.json")  # 原版 OSC_POSE
env = suite.make(
    "LiftTest", robots="UR5e", gripper_types="default", controller_configs=cc,
    has_renderer=False, render_camera="frontview",
    camera_names=("agentview", "robot0_eye_in_hand"),
    control_freq=20, has_offscreen_renderer=True, use_camera_obs=True,
    camera_widths=256, camera_heights=256, horizon=HORIZON + NUM_WAIT, ignore_done=False,
)


def build_obs(obs):
    state = np.concatenate((obs["robot0_joint_pos"], [obs["robot0_gripper_qpos"][0]]))
    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).astype(np.uint8)
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).astype(np.uint8)
    return {"base_rgb": agent, "wrist_rgb": wrist, "state": state, "prompt": PROMPT}


for ep in range(N_EP):
    obs = env.reset()
    obj = env.object.name
    init_h = float(env.sim.data.body_xpos[env.obj_body_id][2])
    print(f"== EP{ep} {obj} init_h={init_h:.3f} ==", flush=True)
    for _ in range(NUM_WAIT):
        obs, _, _, _ = env.step(DUMMY)
    plan = collections.deque()
    min_d, max_l, gc = 1e9, -1e9, None
    success = False
    for step in range(HORIZON):
        if not plan:
            chunk = policy.infer(build_obs(obs))["actions"]
            plan.extend(chunk[:10])
        a = np.array(plan.popleft()[:], dtype=float)
        obs, _, _, _ = env.step(list(a))
        if env._check_success():
            success = True
        eef = np.array(obs["robot0_eef_pos"])
        objp = np.array(env.sim.data.body_xpos[env.obj_body_id])
        d = float(np.linalg.norm(eef - objp))
        lift = float(objp[2] - init_h)
        min_d = min(min_d, d)
        max_l = max(max_l, lift)
        if a[6] > 0:
            gc = d if gc is None else min(gc, d)
        if step % 20 == 0 or step < 3:
            print(f"  s{step:3d} act=[{a[0]:+.2f},{a[1]:+.2f},{a[2]:+.2f}|{a[3]:+.2f},{a[4]:+.2f},{a[5]:+.2f}|g{a[6]:+.2f}] "
                  f"eef-obj={d:.3f} lift={lift:+.3f}", flush=True)
    print(f"  >>> min(eef-obj)={min_d:.3f} max_lift={max_l:+.3f} 夹爪闭合最近={gc} SUCCESS={success}", flush=True)

env.close()
print("DONE", flush=True)
