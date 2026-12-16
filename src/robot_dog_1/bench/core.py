"""The engine of the test bench: one robot, its tools and the LLM agent. No web code here.

Three threads work together:
    worker    (this file)   every job that touches the robot, one at a time
    renderer  (render.py)   draws the newest pose about 25 times per second
    server    (server.py)   talks to the browser and calls the methods of Bench

Rule 1: only the worker touches the robot (simulator, policy, GPU). The server only puts
        jobs in a queue, so it never waits.
Rule 2: Stop is a flag, not a job, because the queue is stuck behind the running command.
"""

import hashlib
import json
import queue
import re
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from robot_dog_1.robot import Robot, from_frame  # first: it sets MUJOCO_GL

from robot_dog_1.agent import MAX_ROUNDS, MODEL, Agent, make_llm
from robot_dog_1.bench import prompts
from robot_dog_1.env import CONTROL_DT
from robot_dog_1.testcases import SUITES, Run, grade
from robot_dog_1.tools import RobotTools, StopTool

ROOT = Path(__file__).resolve().parents[3]  # the project folder
RUNS = ROOT / "bench_runs"  # one .jsonl file of events per command
SUITE_RUNS = RUNS / "suites"  # one .json file per test-suite run
SETTINGS_FILE = ROOT / "bench_settings.json"  # the last LLM settings (never the API key)
ENV_FILE = ROOT / ".env"  # the API key, as BENCH_API_KEY=...
PUBLISH_EVERY = 2  # steps: the renderer gets a pose every 0.04 s (25 fps)
FAST_PUBLISH_EVERY = 10  # steps, in fast mode: the view still moves, at little cost
FALL_BEHIND = 0.1  # s: further behind real time than this, start the clock again


class Latest:
    """A box that holds only the newest value. Writing replaces it; reading never waits."""

    def __init__(self):
        self._lock = threading.Lock()
        self._value, self._version = None, 0

    def put(self, value):
        with self._lock:
            self._value, self._version = value, self._version + 1

    def get(self):
        """(value, version). The version grows by 1 with every put()."""
        with self._lock:
            return self._value, self._version


class Bench:
    def __init__(self, emit):
        """emit(event) sends an event to the browser. It must be safe to call from any thread."""
        self._emit = emit
        self.jobs = queue.Queue()
        self.stop_event = threading.Event()  # Stop was pressed during this job
        self._stop_raised = False  # the robot was already told to stop, once
        self.busy = False
        self.fast = False  # no real time and no pictures (for the test runner)
        self.pose = Latest()  # (qpos list, state dict) for the renderer and the status bar
        self.history = []  # events of the current command, for a page opened later
        self.suite = None  # the test suite that is running or ran last (Tests tab)

        self.settings = {
            "provider": "ollama",  # or "openai" (any OpenAI-compatible API)
            "model": MODEL,
            "base_url": "",  # only for "openai", e.g. https://api.groq.com/openai/v1
            "temperature": 0.0,
            "thinking": False,
            "remember": True,  # keep earlier commands in the chat
            "max_rounds": MAX_ROUNDS,
            "use_reminder": True,
            "prompt_name": prompts.FIRST,
        }
        if SETTINGS_FILE.exists():  # what was chosen last time
            saved = json.loads(SETTINGS_FILE.read_text())
            self.settings |= {k: v for k, v in saved.items() if k in self.settings}
        self.api_key = read_env().get("BENCH_API_KEY")  # never sent to the browser
        try:
            self.prompt, self.reminder = prompts.load(self.settings["prompt_name"])
        except (OSError, ValueError):  # deleted, or an unsaved prompt was in use
            self.settings["prompt_name"] = prompts.names()[0]
            self.prompt, self.reminder = prompts.load(self.settings["prompt_name"])
        self.prompt_name = self.settings["prompt_name"]

        self.ready = threading.Event()  # set when the robot and the policy are loaded
        threading.Thread(target=self._worker, name="worker", daemon=True).start()

    # --------------------------------------- called by the server: only jobs and flags

    def command(self, text):
        self.jobs.put(lambda: self._run(text))

    def stop(self):
        """Stop the running command, and drop the ones that are waiting."""
        while not self.jobs.empty():
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.stop_event.set()

    def reset(self):
        """Stop, then put the robot back at the start. Never in the middle of a tool."""
        self.stop()
        self.jobs.put(self._reset)

    def run_suite(self, name, fast=True):
        """Run every test of a suite (see testcases.SUITES) and grade it."""
        if name in SUITES:
            self.jobs.put(lambda: self._suite(name, fast))

    def clear_chat(self):
        self.jobs.put(lambda: self.agent.clear())

    def configure(self, settings=None, api_key=None, prompt=None, prompt_name=None, reminder=None):
        """Change the LLM, the prompt or the reminder. Takes effect with a new, empty chat."""
        self.jobs.put(lambda: self._configure(settings, api_key, prompt, prompt_name, reminder))

    def public_settings(self):
        """Everything the page may show. Not the API key, only whether there is one."""
        return self.settings | {
            "prompt_name": self.prompt_name,
            "prompt_hash": _hash(self.prompt),
            "has_api_key": bool(self.api_key),
            "prompt": self.prompt,
            "reminder_text": self.reminder,
        }

    # --------------------------------------------------------- the worker thread

    def _worker(self):
        self.robot = Robot()  # loads the policy on the GPU: a few seconds
        self.robot.on_step = self._on_step
        self.robot.path = []  # (x, y, heading) in world axes every step, for the test checks
        self.tools = RobotTools(self.robot)
        self._build_agent()
        self._next_tick, self._steps = time.perf_counter(), 0
        self._publish()
        self.ready.set()
        while True:
            job = self.jobs.get()  # waits here while idle
            self.stop_event.clear()  # a new job starts with Stop off
            self._stop_raised = False
            self._set_busy(True)
            try:
                job()
            except Exception as error:  # show it on the page, and keep the worker alive
                traceback.print_exc()
                self._emit({"type": "error", "text": f"{type(error).__name__}: {error}"})
            finally:
                self._set_busy(False)
                self._publish()

    def _on_step(self, robot):
        """Called by the robot after every 0.02 s step (Robot.on_step)."""
        robot.path.append(tuple(robot._true))
        self._steps += 1
        if self.fast:
            if self._steps % FAST_PUBLISH_EVERY == 0:
                self._publish()
        else:
            # 1. Real time: sleep until the next tick of a 50 Hz clock
            self._next_tick += CONTROL_DT
            wait = self._next_tick - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -FALL_BEHIND:  # e.g. after the robot stood still: don't rush
                self._next_tick = time.perf_counter()
            # 2. Every 2nd step, the newest pose for the renderer
            if self._steps % PUBLISH_EVERY == 0:
                self._publish()
        # 3. Stop: once per press, so that _settle() can still bring the robot to rest
        if self.stop_event.is_set() and not self._stop_raised:
            self._stop_raised = True
            raise StopTool("stopped by user")

    def _publish(self):
        r = self.robot
        qpos = r.env.sim.qpos[0].tolist()  # 19 numbers from the GPU
        s = r.state
        # Where the robot believes it is, in world axes, for the blue trail on the floor
        believed_world = from_frame((s.x, s.y, s.heading), r._origin)[:2]
        state = asdict(s) | {"true_pose": list(r.true_pose()), "believed_world": believed_world}
        self.pose.put((qpos, state))

    def _run(self, text):
        self.history = []
        self.robot.label = ""
        RUNS.mkdir(exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]
        path = RUNS / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{slug}.jsonl"
        about = {
            "provider": self.settings["provider"],
            "model": self.settings["model"],
            "prompt_name": self.prompt_name,
            "prompt_hash": _hash(self.prompt),
            "reminder": self.settings["use_reminder"],
        }
        with path.open("w") as log:

            def emit(event):
                event = event | {"time": round(time.time(), 3)}
                if event["type"] == "run_start":
                    event |= about
                self.history.append(event)
                log.write(json.dumps(event, default=str) + "\n")
                log.flush()
                self._emit(event)

            self._next_tick = time.perf_counter()
            try:
                return self.agent.run(text, show=lambda line: None, emit=emit,
                                      should_stop=self.stop_event.is_set)  # fmt: skip
            except Exception as error:  # e.g. Ollama is not running, or a wrong API key
                traceback.print_exc()
                emit({"type": "run_end", "answer": None, "why": "error",
                      "error": f"{type(error).__name__}: {error}"})  # fmt: skip
                return None

    def _reset(self):
        self.robot.reset()
        self.robot.path = []
        self.agent.clear()
        self.history = []
        self._emit({"type": "reset"})

    def _suite(self, name, fast):
        """Every test: reset, fresh chat, run the command, grade the true path."""
        cases = SUITES[name]
        s = self.settings
        self.suite = {
            "suite": name, "model": s["model"], "provider": s["provider"],
            "prompt_name": self.prompt_name, "prompt_hash": _hash(self.prompt),
            "reminder": s["use_reminder"], "thinking": s["thinking"], "fast": fast,
            "started": datetime.now().isoformat(timespec="seconds"),
            "total": len(cases), "results": [], "stopped": False,
        }  # fmt: skip
        self._emit({"type": "suite_start"} | {k: v for k, v in self.suite.items() if k != "results"})
        remember, self.agent.remember = self.agent.remember, False  # tests must not mix
        self.fast = fast
        try:
            for test, (command, checks) in cases.items():
                if self.stop_event.is_set():
                    self.suite["stopped"] = True
                    break
                self._reset()
                answer = self._run(command)
                run = Run(self.robot, self.agent, answer)
                passed, failed = grade(run, checks, fell=self.robot.state.status == "fallen")
                end = self.history[-1] if self.history else {}
                result = {
                    "test": test, "command": command, "passed": passed, "failed": failed,
                    "end": [round(v, 2) for v in run.end], "rounds": end.get("rounds", 0),
                    "seconds": end.get("seconds", 0), "sim_seconds": round(run.seconds, 1),
                    "tokens": end.get("tokens_in", 0) + end.get("tokens_out", 0),
                    "events": list(self.history),
                }  # fmt: skip
                self.suite["results"].append(result)
                self._emit({"type": "test_result", "index": len(self.suite["results"])} | result)
        finally:
            self.fast = False
            self.agent.remember = remember
            results = self.suite["results"]
            self.suite["passed"] = sum(r["passed"] for r in results)
            SUITE_RUNS.mkdir(parents=True, exist_ok=True)
            model = re.sub(r"[^A-Za-z0-9.]+", "-", s["model"])
            file = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{model}_{self.prompt_name}_{name}.json"
            (SUITE_RUNS / file).write_text(json.dumps(self.suite | {"file": file}, default=str))
            self.suite["file"] = file
            self._emit({"type": "suite_end", "file": file, "passed": self.suite["passed"],
                        "done": len(results), "total": self.suite["total"],
                        "stopped": self.suite["stopped"]})  # fmt: skip

    def _configure(self, settings, api_key, prompt, prompt_name, reminder):
        if settings:
            self.settings |= {k: v for k, v in settings.items() if k in self.settings}
        if api_key:  # an empty field keeps the saved key
            self.api_key = api_key
            write_env("BENCH_API_KEY", api_key)
        if prompt is not None:
            self.prompt, self.prompt_name = prompt, prompt_name or "unsaved"
        if reminder is not None:
            self.reminder = reminder
        if self.prompt_name != "unsaved":
            self.settings["prompt_name"] = self.prompt_name
        SETTINGS_FILE.write_text(json.dumps(self.settings, indent=2))
        self._build_agent()
        self.history = []
        self._emit({"type": "settings", "settings": self.public_settings()})

    def _build_agent(self):
        s = self.settings
        llm = make_llm(
            s["provider"], s["model"], temperature=s["temperature"], thinking=s["thinking"],
            base_url=s["base_url"], api_key=self.api_key,
        )  # fmt: skip
        self.agent = Agent(
            self.tools, llm=llm, prompt=self.prompt,
            reminder=self.reminder if s["use_reminder"] else None,
            remember=s["remember"], max_rounds=s["max_rounds"],
        )  # fmt: skip

    def _set_busy(self, busy):
        self.busy = busy
        self._emit({"type": "busy", "value": busy})


def read_env():
    """The KEY=value lines of .env as a dictionary."""
    if not ENV_FILE.exists():
        return {}
    pairs = (line.split("=", 1) for line in ENV_FILE.read_text().splitlines() if "=" in line)
    return {key.strip(): value.strip() for key, value in pairs}


def write_env(key, value):
    """Set one KEY=value line in .env, keeping the others. Only you can read the file."""
    values = read_env() | {key: value}
    ENV_FILE.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    ENV_FILE.chmod(0o600)


def _hash(text):
    """A short fingerprint of a prompt: the same text always gives the same 8 letters."""
    return hashlib.sha1(text.encode()).hexdigest()[:8]
