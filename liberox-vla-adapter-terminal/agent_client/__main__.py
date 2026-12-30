"""Run one generated policy: ``python -m agent_client policy.py --socket PATH``.

The policy file defines ``run(robot)``. Returning means the sub-goal is done,
raising ``PolicyStuck`` means it is stuck; any other exception is a crash, which
the platform records as an error.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

from .robot import EpisodeEnded, PolicyStuck, Robot

# The platform keeps recording for two seconds after success. Holding still that
# long lets it confirm the result instead of being cut off by an early finish.
SETTLE_STEPS = 40


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--failure-mode", default="")
    parser.add_argument("--author-model", default="")
    args = parser.parse_args(argv)
    source = args.policy.read_bytes()
    spec = importlib.util.spec_from_file_location("takeover_policy", args.policy)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(args.policy.resolve().parent))
    spec.loader.exec_module(module)
    robot = Robot.connect(args.socket, client={
        "name": args.policy.name, "policy_sha256": hashlib.sha256(source).hexdigest(),
        "failure_mode": args.failure_mode, "author_model": args.author_model})
    try:
        try:
            module.run(robot)
            if not robot.finished:
                robot.hold(SETTLE_STEPS)
                robot.finish("subgoal_done")
        except PolicyStuck as exc:
            robot.finish("stuck", str(exc))
    except EpisodeEnded as exc:
        print(f"Run ended by the platform: {exc}")
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
