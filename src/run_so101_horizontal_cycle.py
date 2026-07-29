"""
MuJoCo Pick & Place — 5 Colored Balls
Real gripper behaviour:
  - Gripper CLOSED while traveling to above ball
  - Ball top (z=0.08) + 0.005m = z=0.085: gripper FULLY OPENS (just above ball)
  - Arm descends with gripper open → finger tips reach z=0.02 (0.02 below ball center)
  - Gripper CLOSES with gap=0.052m (ball dia 0.08 - 0.028 press) → ball cannot escape
  - Weld ON  → ball locked to gripper
  - Lift → carry → lower into box → weld OFF + open → return home
  - Repeat for next ball, then reset all balls and loop

CHANGES:
  1. Green ball: wrist motor rotates 90° for better grip alignment
  2. Yellow ball: moved between RED and GREEN — (0.34, -0.15)
  3. Drop positions: 4 balls at box corners, last ball at box center
"""

import mujoco
import mujoco.viewer
import numpy as np
import time, os

XML_PATH = os.path.join(os.path.dirname(__file__), "so101_horizontal.xml")

# ── PD gains ──────────────────────────────────────────────────────────────
KP, KD, SPEED = 8.0, 2.0, 0.5

# ── Arm geometry (must match XML) ─────────────────────────────────────────
BASE_Z = 0.16
L1     = 0.35
L2     = 0.30 + 0.024 + 0.024 + 0.015 + 0.16   # = 0.523

# ── Finger actuator values ────────────────────────────────────────────────
F_OPEN_L,  F_OPEN_R  =  0.000,  0.000
F_CLOSE_L, F_CLOSE_R =  0.024, -0.024

# ── Ball definitions ──────────────────────────────────────────────────────
BALL_R        = 0.04
BALL_TOP      = BALL_R * 2
BALL_CENTER_Z = BALL_R

GRASP_Z  = BALL_CENTER_Z - 0.04
OPEN_Z   = BALL_TOP + 0.005
ABOVE_Z  = GRASP_Z + 0.35

# ── Target box drop positions ─────────────────────────────────────────────
# Box center at (0.0, 0.70), inner half-size ≈ 0.13m (wall at 0.14, wall thickness 0.008)
# 4 corners offset, last ball at center
BOX_X, BOX_Y = 0.0, 0.70
DROP_Z  = 0.06 + BALL_R + 0.03
CORNER_OFFSET = 0.08   # offset from center toward each corner (safe inside box walls)

# Drop positions: [front-left, front-right, back-left, back-right, center]
# Order matches BALL_DEFS order (red, green, blue, yellow, purple)
DROP_POSITIONS = [
    (BOX_X - CORNER_OFFSET, BOX_Y - CORNER_OFFSET),   # red    → front-left corner
    (BOX_X + CORNER_OFFSET, BOX_Y - CORNER_OFFSET),   # green  → front-right corner
    (BOX_X - CORNER_OFFSET, BOX_Y + CORNER_OFFSET),   # blue   → back-left corner
    (BOX_X + CORNER_OFFSET, BOX_Y + CORNER_OFFSET),   # yellow → back-right corner
    (BOX_X,                 BOX_Y),                    # purple → center
]

# ── Ball definitions ──────────────────────────────────────────────────────
# use_wrist_flip=True → wrist rotates 90° before gripping (only for green now)
# YELLOW moved to (0.34, -0.15): between RED and GREEN, no wrist flip needed
BALL_DEFS = [
    {"name":"ball_red",    "jname":"jball_red",    "weld":"weld_red",    "color":"RED",
     "pos": np.array([ 0.40,  0.00, BALL_R]), "use_wrist_flip": False},
    {"name":"ball_green",  "jname":"jball_green",  "weld":"weld_green",  "color":"GREEN",
     "pos": np.array([ 0.28, -0.30, BALL_R]), "use_wrist_flip": True},
    {"name":"ball_blue",   "jname":"jball_blue",   "weld":"weld_blue",   "color":"BLUE",
     "pos": np.array([ 0.28,  0.30, BALL_R]), "use_wrist_flip": False},
    {"name":"ball_yellow", "jname":"jball_yellow", "weld":"weld_yellow", "color":"YELLOW",
     "pos": np.array([ 0.34, -0.15, BALL_R]), "use_wrist_flip": True},  # ← moved between RED and GREEN
    {"name":"ball_purple", "jname":"jball_purple", "weld":"weld_purple", "color":"PURPLE",
     "pos": np.array([ 0.00,  0.40, BALL_R]), "use_wrist_flip": False},
]

# ── Joint / actuator names ────────────────────────────────────────────────
ARM_JOINTS = ["ball_joint","shoulder_joint","elbow_joint","wrist_joint","gripper_joint"]
MOTOR_MAP  = {
    "ball_joint":     "ball_motor",
    "shoulder_joint": "shoulder_motor",
    "elbow_joint":    "elbow_motor",
    "wrist_joint":    "wrist_motor",
    "gripper_joint":  "gripper_motor",
}
HOME = {j: 0.0 for j in ARM_JOINTS}

# ── IK ────────────────────────────────────────────────────────────────────
def ik(x, y, z):
    yaw  = np.degrees(np.arctan2(y, x))
    r    = np.hypot(x, y)
    dz   = z - BASE_Z
    d    = np.clip(np.hypot(r, dz), abs(L1-L2)+1e-6, (L1+L2)-1e-6)
    cose = np.clip((d**2 - L1**2 - L2**2) / (2*L1*L2), -1, 1)
    elbow = np.degrees(np.arccos(cose))
    beta  = np.degrees(np.arctan2(r, dz))
    gamma = np.degrees(np.arctan2(L2*np.sin(np.radians(elbow)),
                                   L1+L2*np.cos(np.radians(elbow))))
    return yaw, np.clip(beta-gamma,-90,90), np.clip(elbow,-150,150)

def pose(x, y, z, wrist_deg=0.0):
    """Build a joint pose dict. wrist_deg sets wrist_joint angle in degrees."""
    yaw, sh, el = ik(x, y, z)
    return {"ball_joint":yaw, "shoulder_joint":sh, "elbow_joint":el,
            "wrist_joint":wrist_deg, "gripper_joint":0.0}

# Build plans
def make_plans():
    plans = []
    for idx, b in enumerate(BALL_DEFS):
        bx, by = b["pos"][0], b["pos"][1]
        drop_x, drop_y = DROP_POSITIONS[idx]

        # wrist angle: 90° only for green, 0° for all others
        wrist_grip = 90.0 if b["use_wrist_flip"] else 0.0
        wrist_place = 0.0

        p = dict(b)
        p["pose_above"]  = pose(bx, by, ABOVE_Z,          wrist_deg=0.0)
        p["pose_open"]   = pose(bx, by, OPEN_Z,           wrist_deg=wrist_grip)
        p["pose_grasp"]  = pose(bx, by, GRASP_Z,          wrist_deg=wrist_grip)
        p["pose_lift"]   = pose(bx, by, ABOVE_Z,          wrist_deg=wrist_grip)
        p["pose_aplace"] = pose(drop_x, drop_y, DROP_Z + 0.25, wrist_deg=wrist_place)
        p["pose_place"]  = pose(drop_x, drop_y, DROP_Z,        wrist_deg=wrist_place)
        p["drop_xy"]     = (drop_x, drop_y)
        plans.append(p)
    return plans

# ── Helpers ───────────────────────────────────────────────────────────────
def get_jids(model):
    return {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ARM_JOINTS}

def get_aids(model):
    names = list(MOTOR_MAP.values()) + ["motor_fl","motor_fr"]
    return {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in names}

def to_rad(d): return {k: np.deg2rad(v) for k, v in d.items()}

def at_target(data, model, jids, trad, thr=0.05):
    return all(abs(data.qpos[model.jnt_qposadr[jid]] - trad[jn]) < thr
               for jn, jid in jids.items())

def pd(data, model, jids, aids, trad):
    for jn, jid in jids.items():
        qa = model.jnt_qposadr[jid]; va = model.jnt_dofadr[jid]
        err = trad[jn] - data.qpos[qa]
        cv  = np.clip((KP*err - KD*data.qvel[va]) * SPEED, -1.0, 1.0)
        data.ctrl[aids[MOTOR_MAP[jn]]] = cv

def set_fingers(data, aids, closed):
    data.ctrl[aids["motor_fl"]] = F_CLOSE_L if closed else F_OPEN_L
    data.ctrl[aids["motor_fr"]] = F_CLOSE_R if closed else F_OPEN_R

def move(model, data, viewer, jids, aids, ang_deg, timeout=7.0):
    tr = to_rad(ang_deg); t0 = data.time
    while (data.time - t0) < timeout:
        pd(data, model, jids, aids, tr)
        mujoco.mj_step(model, data)
        if viewer: viewer.sync()
        if at_target(data, model, jids, tr): break
        time.sleep(model.opt.timestep)

def wait(model, data, viewer, jids, aids, ang_deg, secs):
    tr = to_rad(ang_deg); t0 = data.time
    while (data.time - t0) < secs:
        pd(data, model, jids, aids, tr)
        mujoco.mj_step(model, data)
        if viewer: viewer.sync()
        time.sleep(model.opt.timestep)

def set_weld(model, name, on):
    eid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
    model.eq_active0[eid] = int(on)

def reset_ball(model, data, b):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, b["jname"])
    qa  = model.jnt_qposadr[jid]; da = model.jnt_dofadr[jid]
    data.qpos[qa:qa+3] = b["pos"]; data.qpos[qa+3:qa+7] = [1,0,0,0]
    data.qvel[da:da+6] = 0.0

# ── Main ──────────────────────────────────────────────────────────────────
def run():
    print("="*60)
    print("  Pick & Place — 5 Balls  [YELLOW BETWEEN RED & GREEN + CORNER DROP]")
    print(f"  BALL_CENTER_Z = {BALL_CENTER_Z:.3f}m")
    print(f"  OPEN_Z   = {OPEN_Z:.3f}m  (ball top {BALL_TOP:.3f} + 0.005)")
    print(f"  GRASP_Z  = {GRASP_Z:.3f}m")
    print(f"  Grip gap = {(0.05 - F_CLOSE_L)*2:.3f}m  (ball dia 0.08 → press 0.028m)")
    print(f"  Green → wrist 90° flip  |  Yellow → (0.34, -0.15), no flip")
    print(f"  Drop layout: 4 corners + center")
    print("="*60)

    if not os.path.exists(XML_PATH):
        raise FileNotFoundError(XML_PATH)

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data  = mujoco.MjData(model)
    jids  = get_jids(model)
    aids  = get_aids(model)
    plans = make_plans()

    mujoco.mj_resetData(model, data)
    for b in BALL_DEFS: set_weld(model, b["weld"], False)
    set_fingers(data, aids, closed=True)
    mujoco.mj_forward(model, data)

    print("\nIK check:")
    for p in plans:
        g = p["pose_grasp"]
        print(f"  {p['color']:8s}  yaw={g['ball_joint']:6.1f}"
              f"  sh={g['shoulder_joint']:5.1f}  el={g['elbow_joint']:5.1f}"
              f"  wrist={g['wrist_joint']:5.1f}  {'← WRIST FLIP 90°' if p['use_wrist_flip'] else ''}")
    print("\nDrop positions:")
    for idx, p in enumerate(plans):
        dx, dy = p["drop_xy"]
        label = "CENTER" if idx == 4 else f"CORNER-{idx+1}"
        print(f"  {p['color']:8s}  → ({dx:.3f}, {dy:.3f})  [{label}]")

    cycle = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0,0,0.35]
        viewer.cam.distance  = 2.8
        viewer.cam.elevation = -22
        viewer.cam.azimuth   = 140

        print("\nSimulation running. Close viewer to quit.\n")

        while viewer.is_running():
            cycle += 1
            print(f"\n{'='*50}  CYCLE {cycle}  {'='*50}")

            for ball in plans:
                if not viewer.is_running(): break
                c = ball["color"]
                flip_info = " [WRIST 90°]" if ball["use_wrist_flip"] else ""
                print(f"\n--- {c}{flip_info} ---")

                # 1. HOME, gripper CLOSED
                print(f"[1] Home, gripper CLOSED")
                set_fingers(data, aids, closed=True)
                move(model, data, viewer, jids, aids, HOME)

                # 2. Rotate yaw toward ball (wrist stays 0° until above ball)
                pre_rot = dict(HOME)
                pre_rot["ball_joint"] = ball["pose_grasp"]["ball_joint"]
                print(f"[2] Yaw toward {c}")
                move(model, data, viewer, jids, aids, pre_rot)

                # 3. Move to ABOVE ball (closed, wrist 0°)
                print(f"[3] Above {c}")
                move(model, data, viewer, jids, aids, ball["pose_above"])

                # 4. For wrist-flip balls: rotate wrist 90° while above ball
                if ball["use_wrist_flip"]:
                    print(f"[4a] Wrist flip to 90° above {c}")
                    wrist_flip_pose = dict(ball["pose_above"])
                    wrist_flip_pose["wrist_joint"] = 90.0
                    move(model, data, viewer, jids, aids, wrist_flip_pose, timeout=4.0)

                # 5. Descend to OPEN level (z=0.085), gripper still CLOSED
                print(f"[4] Descend to open level (z={OPEN_Z:.3f}m)")
                move(model, data, viewer, jids, aids, ball["pose_open"])

                # 6. OPEN gripper fully at z=0.085
                print(f"[5] Gripper FULLY OPEN at z={OPEN_Z:.3f}m")
                set_fingers(data, aids, closed=False)
                wait(model, data, viewer, jids, aids, ball["pose_open"], 0.30)

                # 7. Descend to GRASP level (z=0.00m)
                print(f"[6] Descend to grasp (z={GRASP_Z:.3f}m, gripper OPEN)")
                move(model, data, viewer, jids, aids, ball["pose_grasp"], timeout=6.0)

                # 8. CLOSE gripper firmly
                print(f"[7] Gripper CLOSE — gripping {c}")
                set_fingers(data, aids, closed=True)
                wait(model, data, viewer, jids, aids, ball["pose_grasp"], 0.6)

                # 9. Weld ON
                set_weld(model, ball["weld"], True)
                print(f"[8] Weld ON — {c} secured!")
                wait(model, data, viewer, jids, aids, ball["pose_grasp"], 0.4)

                # 10. LIFT (wrist still at grip angle)
                print(f"[9] Lifting {c}")
                move(model, data, viewer, jids, aids, ball["pose_lift"], timeout=6.0)

                # 11. Carry to above target drop position (wrist returns to 0°)
                print(f"[10] Carry to drop position {ball['drop_xy']}")
                move(model, data, viewer, jids, aids, ball["pose_aplace"], timeout=7.0)

                # 12. Lower into box
                print(f"[11] Lower into box")
                move(model, data, viewer, jids, aids, ball["pose_place"], timeout=5.0)

                # 13. Release
                print(f"[12] Release {c}")
                set_weld(model, ball["weld"], False)
                set_fingers(data, aids, closed=False)
                wait(model, data, viewer, jids, aids, ball["pose_place"], 0.4)

                # 14. Back to home
                print(f"[13] Return home")
                move(model, data, viewer, jids, aids, HOME, timeout=6.0)
                print(f"  {c} done!")

            if viewer.is_running():
                print(f"\nCycle {cycle} done! Resetting all balls...")
                for b in BALL_DEFS:
                    set_weld(model, b["weld"], False)
                    reset_ball(model, data, b)
                set_fingers(data, aids, closed=True)
                mujoco.mj_forward(model, data)
                time.sleep(0.5)

    print("Simulation ended.")

if __name__ == "__main__":
    run()