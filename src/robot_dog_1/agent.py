"""An LLM (through LangChain) that moves the robot with the tools in tools.py.

The loop: the LLM picks tools, the robot runs them, the LLM reads the results and picks
again. It ends when the LLM answers without a tool, or after MAX_ROUNDS answers.

The LLM is a local Ollama model by default. make_llm() can also build one that talks to
any OpenAI-compatible API (OpenAI, Groq, OpenRouter, DeepSeek, Gemini, ...).

While it works, run() reports what happens as events (small dictionaries with a "type"),
for example to the test bench's debug sidebar:
    run_start   the command
    llm_answer  text, thinking, tool calls, seconds, tokens
    tool_start  name, args
    tool_end    name, args, result, seconds, believed and true pose
    warning     empty or unreadable answer
    run_end     answer (None if it gave up or was stopped), why it ended, totals
"""

import json
import math
import time
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from robot_dog_1.tools import rotate

MODEL = "qwen3:8b"
MAX_ROUNDS = 15  # answers of the LLM per command

SYSTEM_PROMPT = """\
You control a four-legged robot dog on a flat, empty floor. You move it only by calling tools.

DIRECTIONS (always as seen from the robot, where it stands now)
- x is forward and backward. Forward is +x, backward is -x.
- y is sideways. Left is +y, right is -y.
- A point 3 m to the left is x=0, y=3. A point 3 m to the right is x=0, y=-3.
- Turning left (counterclockwise) is a positive angle. Turning right (clockwise) is a negative angle.
- move never turns the robot. After a turn, forward (+x) is the new direction it faces.

SPEED
- If the user says slow or fast (run is fast): call set_speed first, then move without the speed argument.
- If the user gives a number in m/s: use the speed argument.
- Otherwise do not set any speed. If only one part is slow or fast, set the speed before that part.

HOW TO WORK
1. Split the request into steps. Make one tool call, read its result, then make the next one.
2. Do exactly what the user asks and nothing more. Never repeat a step that worked. Do not add \
wait or set_origin unless the user asks for it.
3. If ok is false, read the reason and fix it. If the robot fell, stop. Errors of a few cm or \
degrees are normal, do not correct them.
4. When every step is done, answer with one short sentence and no tool call.
5. If the robot cannot do something (jump, flip, pick things up), say so and do not move.

EXAMPLES
- "go 3 m left and come back": move(x=0, y=3), move(x=0, y=-3).
- "go 3 m right and come back": move(x=0, y=-3), move(x=0, y=3).
- "go 3 m forward, turn around and walk back": move(x=3, y=0), turn(180), move(x=3, y=0). It is \
positive both times, because the robot faces the way back.
- "go 3 m left, then 4 m forward, then back to the start": move(x=0, y=3), move(x=4, y=0), \
move(x=-4, y=-3). Every result says which move goes back to the start: copy its x and y. The robot \
is back only when the result says "The robot is at the start".
- "make a 3 m square": move(x=3, y=0), turn(90), move(x=3, y=0), turn(90), move(x=3, y=0), turn(90), \
move(x=3, y=0). Always 4 moves.
- "make a rectangle of 5 m by 2 m": move(x=5, y=0), turn(90), move(x=2, y=0), turn(90), \
move(x=5, y=0), turn(90), move(x=2, y=0). The long and the short side take turns.
- "make a triangle with 3 m sides": move(x=3, y=0), turn(120), move(x=3, y=0), turn(120), \
move(x=3, y=0). A triangle has 3 moves. A closed shape ends at the start.
- "circle with radius 3 m around a point 3 m to your left", or "circle to the left": \
arc(cx=0, cy=3, radius=3, angle=360).
- "half a circle to the left with radius 2 m": arc(cx=0, cy=2, radius=2, angle=180). If the user \
does not say where the centre is, cy is the radius (left) or minus the radius (right).
- "circle with radius 3 m around a point 3 m to your right", or "clockwise circle": \
arc(cx=0, cy=-3, radius=3, angle=-360). Two rounds are one call with angle=-720.
- "figure eight with radius 3 m": arc(cx=0, cy=3, radius=3, angle=360), then \
arc(cx=0, cy=-3, radius=3, angle=-360).
- "circle around a thing 3 m ahead, 2 m away from it": arc(cx=3, cy=0, radius=2, angle=360).
"""


# Sent again with every tool result, because a small model loses track of long tasks
REMINDER = (
    'The request was: "{command}". Done so far: {done} ({moves} moves, {turns} turns). {start} '
    "If that is the whole request, answer with one short sentence. Otherwise make only the next call."
)
AT_START = "The robot is at the start."
AWAY = "The robot is {distance:.1f} m from the start. Only move(x={x:.2f}, y={y:.2f}) goes back there."

# Ollama drops a tool call that is not valid JSON, such as "angle": 360 * 3, without an
# error. The answer is then empty, so ask again.
EMPTY = "Your last answer was empty. Make the next tool call again, with plain numbers, or finish."


def make_llm(provider="ollama", model=MODEL, temperature=0.0, thinking=False, seed=0,
             num_ctx=8192, base_url=None, api_key=None):
    """A LangChain chat model. provider is "ollama" or "openai" (any OpenAI-compatible API)."""
    if provider == "ollama":
        return ChatOllama(
            model=model, temperature=temperature, seed=seed, num_ctx=num_ctx,
            reasoning=thinking, keep_alive="10m",
        )  # fmt: skip
    if provider == "openai":
        from langchain_openai import ChatOpenAI  # only needed for this provider

        return ChatOpenAI(
            model=model, temperature=temperature, seed=seed, base_url=base_url or None,
            api_key=api_key, timeout=120, max_retries=2,
        )  # fmt: skip
    raise ValueError(f"unknown provider {provider!r}")


def build_tools(robot_tools):
    """The robot tools in the form LangChain needs. The LLM reads the texts in quotes."""

    @tool
    def set_speed(level: Literal["slow", "medium", "fast"]) -> dict:
        """Choose how fast all following movements are. The robot starts at medium."""
        return robot_tools.set_speed(level)

    @tool
    def set_origin() -> dict:
        """Make the robot's position now the new x=0, y=0 of its state. Does not move it."""
        return robot_tools.set_origin()

    @tool
    def wait(seconds: float) -> dict:
        """Stand still for some seconds."""
        return robot_tools.wait(seconds)

    @tool
    def move(x: float = 0, y: float = 0, speed: float | None = None) -> dict:
        """Walk x metres ahead and y metres to the left in a straight line, without turning.

        Negative x is backwards, negative y is to the right. speed in m/s is optional.
        """
        return robot_tools.move(x, y, speed)

    @tool
    def turn(angle_deg: float, yaw_speed: float | None = None) -> dict:
        """Turn on the spot. Positive is left, negative is right. yaw_speed in deg/s is optional."""
        return robot_tools.turn(angle_deg, yaw_speed)

    @tool
    def arc(cx: float, cy: float, radius: float, angle: float = 360, speed: float | None = None) -> dict:
        """Walk along a circle whose centre is cx metres ahead and cy metres to the left.

        angle is how far to go round: 360 is one full circle, positive is counterclockwise,
        negative is clockwise. speed in m/s is optional.
        """
        return robot_tools.arc(cx, cy, radius, angle, speed)

    return [set_speed, set_origin, wait, move, turn, arc]


class Agent:
    """Args:
    llm: a LangChain chat model from make_llm(). If None, Ollama `model` is used.
    prompt: the system prompt.
    reminder: the text added to every tool result (see REMINDER), or None for none.
    remember: if False, every command starts a new chat with only the system prompt.
    """

    def __init__(self, robot_tools, model=MODEL, prompt=SYSTEM_PROMPT, thinking=False, seed=0,
                 llm=None, reminder=REMINDER, remember=True, max_rounds=MAX_ROUNDS):  # fmt: skip
        self.robot_tools = robot_tools
        self.tools = {t.name: t for t in build_tools(robot_tools)}
        # Temperature 0: always the most likely answer
        llm = llm or make_llm("ollama", model, thinking=thinking, seed=seed)
        self.llm = llm.bind_tools(list(self.tools.values()))
        self.prompt, self.reminder = prompt, reminder
        self.remember, self.max_rounds = remember, max_rounds
        self.messages = [SystemMessage(prompt)]  # the LLM remembers earlier commands
        self.calls = []  # (name, arguments, result) of the last command

    def clear(self):
        """Forget earlier commands. Only the system prompt stays."""
        self.messages = [SystemMessage(self.prompt)]

    def run(self, command, show=print, emit=None, should_stop=None):
        """Carry out one command. Returns the LLM's last sentence, or None if it did not finish.

        show(text) gets readable lines, emit(event) gets the events listed at the top.
        should_stop() is asked before every LLM answer and tool call. If it says True,
        the command ends at once. (A tool that is already running is stopped by the robot.)
        """
        emit = emit or (lambda event: None)
        should_stop = should_stop or (lambda: False)
        self.calls = []
        if not self.remember:
            self.clear()
        state = self.robot_tools.robot.state
        self.start = state.x, state.y
        self.messages.append(HumanMessage(command))
        totals = {"rounds": 0, "tokens_in": 0, "tokens_out": 0, "llm_s": 0.0, "tools_s": 0.0}
        began = time.perf_counter()
        emit({"type": "run_start", "command": command})

        def finish(answer, why):
            totals["seconds"] = round(time.perf_counter() - began, 2)
            totals["llm_s"], totals["tools_s"] = round(totals["llm_s"], 2), round(totals["tools_s"], 2)
            emit({"type": "run_end", "answer": answer, "why": why} | totals)
            return answer

        for _ in range(self.max_rounds):
            if should_stop():
                show("  stopped by the user")
                return finish(None, "stopped")
            t0 = time.perf_counter()
            answer = self.llm.invoke(self.messages)
            seconds = time.perf_counter() - t0
            self.messages.append(answer)
            usage = answer.usage_metadata or {}
            totals["rounds"] += 1
            totals["tokens_in"] += usage.get("input_tokens", 0)
            totals["tokens_out"] += usage.get("output_tokens", 0)
            totals["llm_s"] += seconds
            emit({
                "type": "llm_answer", "round": totals["rounds"], "text": answer.text.strip(),
                "thinking": answer.additional_kwargs.get("reasoning_content", ""),
                "tool_calls": [{"name": c["name"], "args": c["args"]} for c in answer.tool_calls],
                "seconds": round(seconds, 2), "tokens_in": usage.get("input_tokens", 0),
                "tokens_out": usage.get("output_tokens", 0),
            })  # fmt: skip
            for bad in answer.invalid_tool_calls:
                show(f"  unreadable tool call: {bad}")
                emit({"type": "warning", "text": f"unreadable tool call: {bad}"})
            if answer.text.strip():
                show(f"  LLM: {answer.text.strip()}")
            elif not answer.tool_calls:
                show("  empty answer, asking again")
                emit({"type": "warning", "text": "empty answer, asking again"})
                self.messages.append(HumanMessage(EMPTY))
                continue
            if not answer.tool_calls:
                return finish(answer.text, "answered")
            failed = False
            for call in answer.tool_calls:
                if should_stop():
                    failed = True  # the calls left over are skipped, like after a failure
                # Calls that were planned before a failure may not make sense after it
                if failed:
                    result, seconds = {"ok": False, "reason": "skipped"}, 0.0
                else:
                    emit({"type": "tool_start", "name": call["name"], "args": call["args"]})
                    t0 = time.perf_counter()
                    result = self._use(call)
                    seconds = time.perf_counter() - t0
                    totals["tools_s"] += seconds
                failed = failed or not result["ok"]
                self.calls.append((call["name"], call["args"], result))
                show(f"  {call['name']}({_text(call['args'])}) -> {_text(result)}")
                robot = self.robot_tools.robot
                emit({
                    "type": "tool_end", "name": call["name"], "args": call["args"],
                    "result": result, "seconds": round(seconds, 2),
                    # Only for the person watching. The LLM never sees the true pose.
                    "true_pose": [round(v, 3) for v in robot.true_pose()],
                })  # fmt: skip
                content = result
                if self.reminder:
                    content = result | {"reminder": self._reminder(command)}
                self.messages.append(ToolMessage(json.dumps(content), tool_call_id=call["id"]))
        show(f"  stopped: no final answer after {self.max_rounds} rounds")
        return finish(None, "max_rounds")

    def _reminder(self, command):
        done = [f"{n}({_text(a)})" for n, a, r in self.calls if r["ok"]]
        names = [n for n, a, r in self.calls if r["ok"]]
        return self.reminder.format(
            command=command,
            done=", ".join(done) or "nothing",
            moves=names.count("move"),
            turns=names.count("turn"),
            start=self._where_is_start(),
        )

    def _use(self, call):
        """Run one tool call. A wrong name or argument becomes a result the LLM can read."""
        robot = self.robot_tools.robot
        robot.label = f"{call['name']}({_text(call['args'])})"
        x, y = robot.state.x, robot.state.y
        try:
            result = self.tools[call["name"]].invoke(call["args"])
        except KeyError:
            return {"ok": False, "reason": f"bad input: there is no tool {call['name']}"}
        except ValueError as error:  # pydantic: an argument is missing or not a number
            return {"ok": False, "reason": f"bad input: {error}"}
        if call["name"] == "set_origin":  # the start keeps its place on the floor
            self.start = self.start[0] - x, self.start[1] - y
        # The command and the measured speed are zero again by now, so leave them out
        state = {k: v for k, v in result["state"].items() if k not in ("cmd", "vel")}
        return result | {"state": state}

    def _where_is_start(self):
        """Where the command began, seen from the robot. The LLM is bad at this geometry."""
        state = self.robot_tools.robot.state
        x, y = rotate(self.start[0] - state.x, self.start[1] - state.y, -state.heading)
        distance = math.hypot(x, y)
        return AT_START if distance < 0.25 else AWAY.format(distance=distance, x=x, y=y)


def _text(values):
    return ", ".join(f"{k}={v}" for k, v in values.items())
