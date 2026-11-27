"""The Pikachu react motion on K1 (k1_pikachu_react): one BeyondMimic policy that plays the 14.3 s react clip once, with
the Pikachu head v1 on. See README.md for the values, how they were chosen and what is not yet checked on K1.

scripts/deploy.py imports every module of every task package and stops at the first error. So that nothing of this
task can stop the other tasks, its code lives in lib/, which has no __init__.py: pkgutil.walk_packages does not go
into it, and it is imported only here, inside the guard. A failure (an import, the cfg) is reported on stderr and
leaves the other tasks registered; k1_pikachu_react is then an unknown task."""
import sys

from booster_deploy.utils.registry import register_task

try:
    from .lib.react import TASK, K1PikachuReactControllerCfg

    register_task(TASK, K1PikachuReactControllerCfg())
except Exception as e:  # noqa: BLE001  (any failure must leave the other tasks usable)
    print(f"[WARN] tasks.pikachu_react: k1_pikachu_react is not registered: {type(e).__name__}: {e}",
          file=sys.stderr, flush=True)
