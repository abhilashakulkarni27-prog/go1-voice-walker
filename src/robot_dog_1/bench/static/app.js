// The test bench page. Talks to server.py:
//   WebSocket /ws : frames (binary JPEG) and events/state (JSON) come in; commands go out
//   /api/...      : models, LLM settings, prompt versions (fetch)

const $ = (id) => document.getElementById(id);
let ws = null;
let settings = {};          // the server's current settings (from "hello" and "settings")
let frames = 0, oldUrl = null;

// ------------------------------------------------------------------ small helpers

// Make an element: el("div", {class: "card"}, "text", child, ...). Text is never read as HTML.
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}
const num = (v, digits = 2) => (typeof v === "number" ? v.toFixed(digits) : String(v));
const args = (a) => Object.entries(a || {}).map(([k, v]) => `${k}=${v}`).join(", ");
function toast(text) {
  const t = el("div", { class: "toast" }, text);
  document.body.append(t);
  setTimeout(() => t.remove(), 2500);
}
function send(message) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(message)); }
async function api(path, body) {
  const options = body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const answer = await fetch(path, options);
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return answer.json();
}

// ------------------------------------------------------------------ WebSocket

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "blob";
  ws.onopen = () => document.body.classList.remove("offline");
  ws.onclose = () => {
    document.body.classList.add("offline");
    $("offline").textContent = "Disconnected. Is scripts/bench.py running? Trying again…";
    setTimeout(connect, 2000);
  };
  ws.onmessage = (msg) => {
    if (msg.data instanceof Blob) return showFrame(msg.data);
    handle(JSON.parse(msg.data));
  };
}

function showFrame(blob) {
  const url = URL.createObjectURL(blob);
  $("view").src = url;
  if (oldUrl) URL.revokeObjectURL(oldUrl);  // free the previous frame
  oldUrl = url;
  frames++;
}
setInterval(() => { $("fps").textContent = `${frames} fps`; frames = 0; }, 1000);

function handle(m) {
  if (m.type === "state") return showState(m);   // 10 times a second: no scrolling
  const stick = nearBottom();                     // only follow if you were already at the bottom
  switch (m.type) {
    case "hello":
      $("cards").replaceChildren();
      run = null;
      applySettings(m.settings);
      setBusy(m.busy);
      $("follow").checked = m.camera.mode === "follow";
      $("top").checked = m.top;
      for (const event of m.history) addEvent(event);
      if (m.suite) { suiteShown = m.suite; renderSuite(); }
      break;
    case "busy": setBusy(m.value); break;
    case "settings":
      applySettings(m.settings);
      $("cards").append(el("div", { class: "divider" },
        `— new chat: ${m.settings.model}, prompt ${m.settings.prompt_name} —`));
      run = null;
      toast(`Now using ${m.settings.model} with prompt ${m.settings.prompt_name}`);
      break;
    case "suite_start":
      suiteShown = { ...m, results: [] };
      $("suite-show").value = "";
      renderSuite();
      break;
    case "test_result":
      if (suiteShown && !suiteShown.file) { suiteShown.results.push(m); renderSuite(); }
      break;
    case "suite_end":
      if (suiteShown && !suiteShown.file) suiteShown.file = m.file;
      loadSuiteList();
      toast(`Suite done: ${m.passed} of ${m.done} passed` + (m.stopped ? " (stopped)" : ""));
      break;
    case "reset":
      $("cards").append(el("div", { class: "divider" }, "— robot reset, chat cleared —"));
      run = null;
      break;
    default: addEvent(m);
  }
  if (stick || m.type === "run_start" || m.type === "hello") scrollCards();
  else $("latest").classList.add("show");
}

function setBusy(busy) { document.body.classList.toggle("busy", busy); }

// ------------------------------------------------------------------ status bar

function showState(s) {
  const [tx, ty, th] = s.true_pose;
  const error = Math.hypot(tx - s.x, ty - s.y);
  const part = (label, value) => el("span", {}, el("b", {}, label + " "), value);
  $("status").replaceChildren(
    el("span", { class: `chip ${s.status}` }, s.status),
    part("believed", `x ${num(s.x)} y ${num(s.y)} h ${num(s.heading, 0)}°`),
    part("true", `x ${num(tx)} y ${num(ty)} h ${num(th, 0)}°`),
    part("drift", `${(error * 100).toFixed(1)} cm`),
    part("cmd", `${num(s.cmd[0])} ${num(s.cmd[1])} m/s ${num(s.cmd[2], 0)}°/s`),
    part("speed", s.speed_level),
    part("t", `${num(s.time, 1)} s`),
  );
}

// ------------------------------------------------------------------ debug cards

let run = null;            // the group of the command that is running now
let runningTool = null;    // the card of the tool that is running now
let toolTimer = null;

function raw(object) {
  return el("details", {}, el("summary", {}, "raw JSON"), el("pre", {}, JSON.stringify(object, null, 2)));
}

function addEvent(e) {
  if (e.type === "run_start") {
    const time = new Date(e.time * 1000).toLocaleTimeString();
    // Fold the earlier commands, so the new one has the room. Click a title to open it again.
    document.querySelectorAll("#cards .run").forEach((r) => r.classList.add("collapsed"));
    run = el("div", { class: "run" },
      el("div", { class: "head" },
        el("div", { class: "cmd" }, `“${e.command}”`),
        el("div", { class: "meta" }, `${time} · ${e.model} · prompt ${e.prompt_name} #${e.prompt_hash}` +
          (e.reminder ? "" : " · no reminder"))),
      el("div", { class: "body" }));
    $("cards").append(run);
    return;
  }
  if (!run) {  // an event without its run_start (e.g. an error): make a group for it
    run = el("div", { class: "run" }, el("div", { class: "head" }, "…"), el("div", { class: "body" }));
    $("cards").append(run);
  }
  const body = run.querySelector(".body");

  if (e.type === "llm_answer") {
    const card = el("div", { class: "card llm" },
      el("div", { class: "top" }, el("b", {}, `LLM #${e.round}`),
        el("span", { class: "t" }, `${num(e.seconds, 1)} s · ${e.tokens_in} in / ${e.tokens_out} out`)),
      e.text ? el("div", { class: "say" }, e.text) : null,
      e.tool_calls.length ? el("div", { class: "call" },
        "→ " + e.tool_calls.map((c) => `${c.name}(${args(c.args)})`).join("; ")) : null,
      !e.text && !e.tool_calls.length ? el("div", { class: "say" }, "(empty answer)") : null,
      e.thinking ? el("details", {}, el("summary", {}, "thinking"), el("pre", {}, e.thinking)) : null);
    body.append(card);
  } else if (e.type === "tool_start") {
    runningTool = el("div", { class: "card tool" },
      el("div", { class: "top" }, el("span", { class: "call" }, `${e.name}(${args(e.args)})`),
        el("span", { class: "t" }, "running…")));
    body.append(runningTool);
    const started = Date.now(), card = runningTool;
    clearInterval(toolTimer);
    toolTimer = setInterval(() => {
      card.querySelector(".t").textContent = `running… ${((Date.now() - started) / 1000).toFixed(1)} s`;
    }, 100);
  } else if (e.type === "tool_end") {
    clearInterval(toolTimer);
    const r = e.result;
    const card = (runningTool && runningTool.isConnected && !runningTool.dataset.done) ? runningTool :
      el("div", { class: "card tool" }, el("div", { class: "top" },
        el("span", { class: "call" }, `${e.name}(${args(e.args)})`), el("span", { class: "t" })));
    card.dataset.done = "1";
    card.classList.add(r.ok ? "ok" : "fail");
    card.querySelector(".t").textContent = `${num(e.seconds, 1)} s`;
    const extras = Object.entries(r).filter(([k]) => !["ok", "reason", "note", "state"].includes(k));
    const st = r.state || {};
    // filter(Boolean): append() would write a left-out part as the text "null"
    card.append(...[
      el("div", { class: "say" }, r.ok ? "✓ ok" : `✗ ${r.reason}`),
      extras.length ? el("div", { class: "kv" }, extras.map(([k, v]) => `${k} ${JSON.stringify(v)}`).join(" · ")) : null,
      r.note ? el("div", { class: "kv" }, `note: ${r.note}`) : null,
      el("div", { class: "kv" },
        `believed (${num(st.x)}, ${num(st.y)}, ${num(st.heading, 0)}°)  true (${num(e.true_pose[0])}, ${num(e.true_pose[1])}, ${num(e.true_pose[2], 0)}°)`),
      raw(r)].filter(Boolean));
    if (!card.isConnected) body.append(card);
    runningTool = null;
  } else if (e.type === "warning" || e.type === "error") {
    body.append(el("div", { class: `card ${e.type}` }, e.text));
  } else if (e.type === "run_end") {
    clearInterval(toolTimer);
    const why = { answered: "done", stopped: "stopped by you", max_rounds: "gave up: round limit", error: "error" }[e.why] || e.why;
    run.classList.add(e.why);
    run.querySelector(".head").append(el("div", { class: "sum" },
      `${why} · ${e.rounds} rounds · ${num(e.seconds, 1)} s · ${e.tokens_in + e.tokens_out} tokens`));
    run.append(el("div", { class: "foot" },
      e.answer ? el("div", {}, e.answer) : null,
      e.error ? el("div", { class: "card error" }, e.error) : null,
      el("div", { class: "meta" }, `${why} · ${e.rounds} rounds · ${num(e.seconds, 1)} s ` +
        `(LLM ${num(e.llm_s, 1)} s, tools ${num(e.tools_s, 1)} s) · ${e.tokens_in} in / ${e.tokens_out} out tokens`)));
    run = null;
  }
}

function nearBottom() {
  const c = $("cards");
  return c.scrollHeight - c.scrollTop - c.clientHeight < 80;
}
function scrollCards() {
  const c = $("cards");
  c.scrollTop = c.scrollHeight;
  $("latest").classList.remove("show");
}
$("cards").addEventListener("scroll", () => { if (nearBottom()) $("latest").classList.remove("show"); });
$("latest").onclick = scrollCards;
// Click a command's title to open or close it
$("cards").addEventListener("click", (e) => {
  const head = e.target.closest(".run > .head");
  if (head) head.parentElement.classList.toggle("collapsed");
});
$("expand-all").onclick = () => {
  const runs = [...document.querySelectorAll("#cards .run")];
  const open = runs.some((r) => r.classList.contains("collapsed"));
  runs.forEach((r) => r.classList.toggle("collapsed", !open));
};

// ------------------------------------------------------------------ command bar

function sendText() {
  const text = $("text").value.trim();
  if (!text) return;
  send({ type: "command", text });
  $("text").value = "";
}
$("send").onclick = sendText;
$("text").onkeydown = (e) => { if (e.key === "Enter") sendText(); };
$("stop").onclick = () => send({ type: "stop" });
$("reset").onclick = () => send({ type: "reset" });
$("clear-chat").onclick = () => { send({ type: "clear_chat" }); toast("The LLM forgot earlier commands"); };
$("clear-cards").onclick = () => { $("cards").replaceChildren(); run = null; };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") send({ type: "stop" }); });

// Camera: drag to turn, scroll to zoom, "follow" to track the robot
let dragging = false;
$("viewbox").onmousedown = (e) => { dragging = true; e.preventDefault(); };
window.addEventListener("mouseup", () => { dragging = false; });
window.addEventListener("mousemove", (e) => {
  if (dragging) send({ type: "camera", dx: e.movementX, dy: e.movementY });
});
$("viewbox").addEventListener("wheel", (e) => {
  e.preventDefault();
  send({ type: "camera", zoom: Math.sign(e.deltaY) });
}, { passive: false });
$("follow").onchange = (e) => send({ type: "camera", mode: e.target.checked ? "follow" : "free" });
$("top").onchange = (e) => send({ type: "camera", top: e.target.checked });

// ------------------------------------------------------------------ left tabs

for (const button of document.querySelectorAll("nav.tabs button[data-tab]")) {
  button.onclick = () => {
    document.querySelectorAll("nav.tabs button, .tab").forEach((n) => n.classList.remove("active"));
    button.classList.add("active");
    $(`tab-${button.dataset.tab}`).classList.add("active");
  };
}
$("fold").onclick = () => $("app").classList.toggle("folded");

// LLM tab
function provider() { return document.querySelector("input[name=provider]:checked")?.value || "ollama"; }
function showProvider() {
  $("tab-llm").classList.toggle("ollama", provider() === "ollama");
  $("tab-llm").classList.toggle("openai", provider() === "openai");
}
document.querySelectorAll("input[name=provider]").forEach((r) => (r.onchange = showProvider));

async function loadModels() {
  const answer = await api("/api/models");
  const select = $("ollama-model");
  const want = settings.provider === "ollama" ? settings.model : select.value;
  select.replaceChildren(...answer.models.map((name) => el("option", { value: name }, name)));
  if (want && !answer.models.includes(want)) select.append(el("option", { value: want }, `${want} (not found)`));
  select.value = want || answer.models[0] || "";
  $("models-error").textContent = answer.error || "";
}
$("refresh-models").onclick = loadModels;

function applySettings(s) {
  settings = s;
  document.querySelector(`input[name=provider][value=${s.provider}]`).checked = true;
  showProvider();
  if (s.provider === "ollama") loadModels(); else $("openai-model").value = s.model;
  $("base-url").value = s.base_url || "";
  $("temperature").value = s.temperature;
  $("max-rounds").value = s.max_rounds;
  $("thinking").checked = s.thinking;
  $("remember").checked = s.remember;
  $("use-reminder").checked = s.use_reminder;
  $("api-key").value = "";
  $("api-key").placeholder = s.has_api_key ? "saved in .env (leave empty to keep it)" : "paste your key";
  $("key-hint").textContent = s.has_api_key ? "A key is saved in .env. It is never sent back to this page." : "";
  $("llm-name").textContent = `${s.model} · ${s.prompt_name}`;
  showPrompt(s.prompt_name, s.prompt, s.reminder_text);
}

$("apply-llm").onclick = async () => {
  const ollama = provider() === "ollama";
  await api("/api/llm", {
    provider: provider(),
    model: ollama ? $("ollama-model").value : $("openai-model").value.trim(),
    base_url: $("base-url").value.trim(),
    api_key: $("api-key").value.trim(),
    temperature: parseFloat($("temperature").value) || 0,
    max_rounds: parseInt($("max-rounds").value) || 15,
    thinking: $("thinking").checked,
    remember: $("remember").checked,
    use_reminder: $("use-reminder").checked,
  });
};

// Prompt tab
let promptName = null;   // the version shown in the editor
async function loadPromptList(select) {
  const answer = await api("/api/prompts");
  const names = [...answer.names];
  if (select === "unsaved" || answer.active === "unsaved") names.unshift("unsaved");
  $("prompt-version").replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  $("prompt-version").value = select || answer.active;
}
function showPrompt(name, prompt, reminder) {
  promptName = name;
  $("prompt-text").value = prompt;
  $("reminder-text").value = reminder;
  $("prompt-active").textContent = `in use: ${name}`;
  countPrompt();
  loadPromptList(name);
}
function countPrompt() {
  const chars = $("prompt-text").value.length;
  $("prompt-count").textContent = `${chars} chars ≈ ${Math.round(chars / 4)} tokens`;
}
$("prompt-text").oninput = countPrompt;
$("prompt-version").onchange = async (e) => {
  if (e.target.value === "unsaved") return;
  const p = await api(`/api/prompts/${e.target.value}`);
  promptName = p.name;
  $("prompt-text").value = p.prompt;
  $("reminder-text").value = p.reminder;
  countPrompt();
};
async function usePrompt(save) {
  const answer = await api("/api/prompts/use", {
    prompt: $("prompt-text").value, reminder: $("reminder-text").value, name: promptName, save,
  });
  if (save) toast(answer.name === promptName ? `No changes: still ${answer.name}` : `Saved as ${answer.name}`);
}
$("prompt-use").onclick = () => usePrompt(false);
$("prompt-save").onclick = () => usePrompt(true);

// ------------------------------------------------------------------ voice (Whisper)
// Click the mic, speak, click again. The browser records; the server's Whisper writes the
// text into the command box. With "auto-send" it is sent at once.

const MAX_RECORDING = 30;  // seconds, then it stops by itself
let recorder = null, recordTimer = null;
$("auto-send").checked = localStorage.getItem("autoSend") === "1";
$("auto-send").onchange = (e) => localStorage.setItem("autoSend", e.target.checked ? "1" : "0");

async function toggleMic() {
  if (recorder) return recorder.stop();  // second click: stop, then onstop sends it
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    return toast(`No microphone: ${error.message}`);
  }
  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());  // the browser's red mic light goes off
    clearInterval(recordTimer);
    recorder = null;
    $("mic").className = "working";
    $("mic").textContent = "…";
    try {
      const answer = await fetch("/api/transcribe", { method: "POST", body: new Blob(chunks) });
      const result = await answer.json();
      if (!answer.ok) throw new Error(result.detail || answer.status);
      $("text").value = result.text;
      $("text").focus();
      toast(`Whisper (${result.device}): ${result.seconds} s`);
      if ($("auto-send").checked && result.text) sendText();
    } catch (error) {
      toast(`Voice failed: ${error.message}`);
    } finally {
      $("mic").className = "";
      $("mic").textContent = "🎤";
    }
  };
  recorder.start();
  const started = Date.now();
  $("mic").className = "recording";
  recordTimer = setInterval(() => {
    const seconds = (Date.now() - started) / 1000;
    $("mic").textContent = `● ${seconds.toFixed(0)} s`;
    if (seconds > MAX_RECORDING) recorder.stop();
  }, 200);
}
$("mic").onclick = toggleMic;
document.addEventListener("keydown", (e) => { if (e.key === "F2") { e.preventDefault(); toggleMic(); } });

// ------------------------------------------------------------------ tests tab

let suiteShown = null;     // the suite in the table: the live one, or a saved one
let suiteCompare = null;   // a saved suite to compare with, or null

$("run-suite").onclick = () => {
  send({ type: "run_suite", suite: $("suite").value, fast: $("suite-mode").value === "fast" });
};

function suiteTitle(s) {
  const when = (s.started || "").replace("T", " ").slice(5, 16);
  const score = `${s.passed ?? "?"}/${s.done ?? s.total}` + (s.done < s.total ? ` of ${s.total}` : "");
  return `${when} · ${s.model} · ${s.prompt_name} · ${s.suite} · ${score}${s.stopped ? " (stopped)" : ""}`;
}

async function loadSuiteList() {
  const { suites } = await api("/api/suites");
  const show = $("suite-show").value, compare = $("suite-compare").value;
  $("suite-show").replaceChildren(el("option", { value: "" }, "latest run (live)"),
    ...suites.map((s) => el("option", { value: s.file }, suiteTitle(s))));
  $("suite-compare").replaceChildren(el("option", { value: "" }, "— nothing —"),
    ...suites.map((s) => el("option", { value: s.file }, suiteTitle(s))));
  $("suite-show").value = show;
  $("suite-compare").value = compare;
}
$("suite-show").onchange = async (e) => {
  if (e.target.value) suiteShown = await api(`/api/suites/${e.target.value}`);
  renderSuite();
};
$("suite-compare").onchange = async (e) => {
  suiteCompare = e.target.value ? await api(`/api/suites/${e.target.value}`) : null;
  renderSuite();
};

function renderSuite() {
  const s = suiteShown;
  if (!s) return;
  const passed = s.results.filter((r) => r.passed).length;
  const done = s.results.length;
  const running = !s.file && done < s.total;
  const line = (x, n, d) => `${x.model} · ${x.prompt_name} · ${x.suite}` +
    `${x.reminder === false ? " · no reminder" : ""} — ${n}/${d} (${d ? Math.round(100 * n / d) : 0}%)`;
  const parts = [el("div", { class: "big" }, `${passed} / ${done}` + (running ? `  (running ${done}/${s.total})` : "")),
    el("div", {}, line(s, passed, done))];
  const then = {};
  if (suiteCompare) {
    for (const r of suiteCompare.results) then[r.test] = r.passed;
    const n = suiteCompare.results.filter((r) => r.passed).length;
    parts.push(el("div", {}, "vs " + line(suiteCompare, n, suiteCompare.results.length)));
  }
  const avg = (key) => done ? (s.results.reduce((a, r) => a + r[key], 0) / done) : 0;
  parts.push(el("div", {}, `average ${avg("seconds").toFixed(1)} s, ${avg("rounds").toFixed(1)} rounds, ${Math.round(avg("tokens"))} tokens per test`));
  $("suite-score").replaceChildren(...parts);

  const head = el("tr", {}, el("th", {}, ""), el("th", {}, "test"), el("th", {}, "failed check"),
    el("th", { class: "num" }, "rounds"), el("th", { class: "num" }, "s"),
    suiteCompare ? el("th", {}, "then") : null);
  const rows = s.results.map((r, i) => {
    let change = "";
    if (suiteCompare && r.test in then) change = then[r.test] === r.passed ? "" : (r.passed ? "▲" : "▼");
    const row = el("tr", { class: "trow", title: r.command },
      el("td", { class: r.passed ? "pass" : "fail" }, r.passed ? "✓" : "✗"),
      el("td", {}, r.test),
      el("td", { class: "why", title: r.failed || "" }, r.failed || ""),
      el("td", { class: "num" }, r.rounds),
      el("td", { class: "num" }, num(r.seconds, 1)),
      suiteCompare ? el("td", { class: change === "▲" ? "up" : change === "▼" ? "down" : "" },
        r.test in then ? (then[r.test] ? "✓" : "✗") + " " + change : "–") : null);
    row.onclick = () => {
      document.querySelectorAll("#suite-table tr.selected").forEach((t) => t.classList.remove("selected"));
      row.classList.add("selected");
      showTestCards(r);
    };
    return row;
  });
  $("suite-table").replaceChildren(head, ...rows);
}

// Show one test's cards in the sidebar (from the saved events)
function showTestCards(r) {
  $("cards").replaceChildren(el("div", { class: "divider" },
    `— test ${r.test}: ${r.passed ? "passed" : "failed: " + r.failed} · true end (${r.end.map((v) => num(v)).join(", ")}) —`));
  run = null;
  for (const event of r.events) addEvent(event);
  $("cards").scrollTop = 0;
}

loadSuiteList();
connect();
