"""Give the LLM simple commands and check where the robot really ends up.

    uv run scripts/test_agent.py                    # the commands used to tune the prompt
    uv run scripts/test_agent.py --new              # commands never used for tuning
    uv run scripts/test_agent.py --model gemma4:e2b  # another Ollama model
    uv run scripts/test_agent.py --only square --video

The commands and their checks are in src/robot_dog_1/testcases.py (the test bench uses
them too). The checks use the simulator's exact pose. The LLM never sees it.
"""

import argparse
import re
import time

from robot_dog_1.robot import CHECKPOINT, Robot  # first: it sets MUJOCO_GL

import warp as wp

from robot_dog_1.agent import MODEL, Agent
from robot_dog_1.testcases import NEW, TUNING, Run
from robot_dog_1.tools import RobotTools


class TestRobot(Robot):
    """Also keeps its path in the world, because set_origin moves the 0,0 of the log."""

    def __init__(self, video_path=None):
        self.path = []
        super().__init__(video_path=video_path)

    def _record(self, qpos):
        super()._record(qpos)
        self.path.append(tuple(self._true))


def main():
    parser = argparse.ArgumentParser(description="Test the LLM on simple commands.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--new", action="store_true", help="the commands not used for tuning")
    parser.add_argument("--all", action="store_true", help="all commands")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="only these commands")
    parser.add_argument("--think", action="store_true", help="let the model think first")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true", help="save a video of each command")
    parser.add_argument("--quiet", action="store_true", help="only the table")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages

    cases = TUNING | NEW if args.only or args.all else NEW if args.new else TUNING
    cases = {k: v for k, v in cases.items() if not args.only or k in args.only}
    table = []
    for name, (command, checks) in cases.items():
        video = None
        if args.video:
            model = re.sub(r"\W+", "-", args.model)
            video = CHECKPOINT.with_name(f"{CHECKPOINT.stem}_llm_{model}_{name}.mp4")
        robot = TestRobot(video)
        agent = Agent(RobotTools(robot), args.model, thinking=args.think, seed=args.seed)
        print(f"\n{name}: {command}", flush=True)
        start = time.time()
        answer = agent.run(command, show=(lambda text: None) if args.quiet else print)
        run = Run(robot, agent, answer)
        passed = answer is not None and robot.state.status != "fallen" and all(c(run) for c in checks)
        robot.close()
        x, y, heading = run.end
        row = f"{'PASS' if passed else 'FAIL'}  {name:13} {len(run.calls):2} calls {time.time() - start:5.1f} s"
        row += f"   true end x {x:+.2f} y {y:+.2f} heading {heading:+.0f}, top speed {run.top_speed:.2f}"
        print(row)
        table.append(row)
    print("\n" + "\n".join(table))
    print(f"\n{sum(row.startswith('PASS') for row in table)} of {len(table)} passed ({args.model})")


if __name__ == "__main__":
    main()
