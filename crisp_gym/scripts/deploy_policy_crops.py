"""deploy_policy.py for checkpoints with crop cameras or SAM3 object inputs.

The same script with the same arguments; only the default policy config
differs: relative_crop_lerobot_policy (crisp_gym/policy/
relative_crop_lerobot_policy.py), whose worker makes the inputs the robot does
not produce from every observation window. deploy_policy.py itself is not
changed and still deploys every other checkpoint.

    python -m crisp_gym.scripts.deploy_policy_crops \\
        --env-config franka_deploy \\
        --path outputs/train/mtdit_tips/checkpoints/last/pretrained_model

Before handing over, it lists what each local checkpoint's pose_repr.json says
the worker will make (or warns that a checkpoint has none of it). An explicit
--policy-config is kept as given.
"""

from __future__ import annotations

import logging
import sys

from crisp_gym.policy import relative_lerobot_policy as rlp
from crisp_gym.policy.relative_crop_lerobot_policy import input_records

POLICY_CONFIG = "relative_crop_lerobot_policy"

logger = logging.getLogger("deploy_policy_crops")


def with_crop_policy(argv: list[str]) -> list[str]:
    """argv with one --policy-config relative_crop_lerobot_policy per --path, unless a policy config is given."""
    if any(a == "--policy-config" or a.startswith("--policy-config=") for a in argv):
        return list(argv)
    paths = sum(1 for a in argv if a == "--path" or a.startswith("--path="))
    extra = []
    for _ in range(max(paths, 1)):
        extra += ["--policy-config", POLICY_CONFIG]
    return list(argv) + extra


def paths_of(argv: list[str]) -> list[str]:
    out = []
    for i, a in enumerate(argv):
        if a == "--path" and i + 1 < len(argv):
            out.append(argv[i + 1])
        elif a.startswith("--path="):
            out.append(a.split("=", 1)[1])
    return out


def describe(path: str) -> str:
    """One line: what the worker will add for this checkpoint, from its pose_repr.json."""
    fixed, objects = input_records(path)
    parts = []
    if fixed:
        parts.append("fixed crops " + ", ".join(f"{c['key']} = box {c['box']}" for c in fixed["crops"])
                     + f" of {fixed['camera']}")
    if objects:
        parts.append(f"SAM3 object targets {objects.get('state_names')}"
                     + (f" + crop {objects['crop_key']}" if objects.get("crop_key") else ""))
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for path in paths_of(argv):
        if rlp.find_pose_repr(path) is None:
            logger.info("%s: no pose_repr.json found here (a policy server label, or a copied "
                        "pretrained_model without it); the worker will report what it makes", path)
            continue
        made = describe(path)
        if made:
            logger.info("%s: the worker will make %s", path, made)
        else:
            logger.warning("%s has no fixed_crops or object_targets in pose_repr.json: it deploys as "
                           "relative_lerobot_policy would (deploy_policy.py is enough)", path)
    from crisp_gym.scripts import deploy_policy

    sys.argv = [sys.argv[0], *with_crop_policy(argv)]
    deploy_policy.main()


if __name__ == "__main__":
    main()
