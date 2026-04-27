import argparse
import os

from omnigibson.macros import gm

import omnigibson as og
from omnigibson.utils.asset_utils import get_available_behavior_1k_scenes
from omnigibson.utils.constants import STRUCTURE_CATEGORIES


def main():
    parser = argparse.ArgumentParser(description="Run a BEHAVIOR-1K scene in headless mode")
    parser.add_argument("--scene", type=str, default=None, help="Scene model name. Lists available scenes if omitted.")
    parser.add_argument("--quick", action="store_true", help="Only load building structure (floors, walls, ceilings)")
    parser.add_argument("--steps", type=int, default=1000, help="Number of simulation steps to run (default: 1000)")
    args = parser.parse_args()

    scenes = get_available_behavior_1k_scenes()

    if args.scene is None:
        print("Available scenes:")
        for i, s in enumerate(scenes):
            print(f"  {i}: {s}")
        print(f"\nRe-run with --scene <name>, e.g.: --scene {scenes[0]}")
        return

    if args.scene not in scenes:
        print(f"Error: '{args.scene}' not found. Available scenes:")
        for s in scenes:
            print(f"  {s}")
        return

    cfg = {
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": args.scene,
        },
    }

    if args.quick:
        cfg["scene"]["load_object_categories"] = list(STRUCTURE_CATEGORIES)

    print(f"Loading scene '{args.scene}' ({'quick' if args.quick else 'full'} mode, {args.steps} steps)...")
    env = og.Environment(configs=cfg)

    for step in range(args.steps):
        env.step([])
        if (step + 1) % 100 == 0:
            print(f"Step {step + 1}/{args.steps}")

    print("Done.")
    og.shutdown()


if __name__ == "__main__":
    main()
