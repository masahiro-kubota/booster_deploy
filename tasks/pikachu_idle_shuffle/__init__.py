"""Pikachu idle and shuffle walk in one policy (booster_train Booster-K1-Pikachu-IdleShuffle-v0), driven by the
velocity command: the Idle motion while the command is zero, the shuffle walk while it is not. k1_pikachu_neck_check
moves only the neck, to check it while K1 hangs before the policy runs."""
from booster_deploy.utils.registry import register_task

from .idle_shuffle import K1PikachuIdleShuffleControllerCfg
from .neck_check import K1PikachuNeckCheckControllerCfg

register_task("k1_pikachu_idle_shuffle", K1PikachuIdleShuffleControllerCfg())
register_task("k1_pikachu_neck_check", K1PikachuNeckCheckControllerCfg())
