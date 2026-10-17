from copy import deepcopy
from tasks.beyond_mimic import K1PikachuIdleControllerCfg, K1PikachuIdleScale0842ControllerCfg
from booster_deploy.utils.registry import register_task

# Experimental motor-side ankle damping from E4310 armature 0.0282528,
# natural frequency 4 Hz, damping ratio 1.5. It is not an exact
# recreation of the simulated closed-link joint-space damping.
K0_IDLE = 2.1302109340993156
ANKLES = ("Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Ankle_Pitch", "Right_Ankle_Roll")
for name, cls in (
    ("k1_idle_real_kd100", K1PikachuIdleControllerCfg),
    ("k1_idle0842_real_kd100", K1PikachuIdleScale0842ControllerCfg),
):
    cfg = deepcopy(cls())
    cfg.robot.joint_damping = list(cfg.robot.joint_damping)
    for joint in ANKLES:
        cfg.robot.joint_damping[cfg.robot.joint_names.index(joint)] = K0_IDLE
    register_task(name, cfg)
