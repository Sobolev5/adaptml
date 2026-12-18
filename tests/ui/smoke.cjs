const { readFileSync } = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { JSDOM, VirtualConsole } = require("jsdom");
const root = path.join(__dirname, "../..");
const read = (file) => readFileSync(path.join(root, file), "utf8");
const doc = read("ui/index.html")
  .replace("/*STYLE*/", read("ui/app.css"))
  .replace(
    "/*SCRIPT*/",
    [
      "ui/i18n.js",
      "ui/plot.js",
      "ui/app.js",
      "ui/knowledge.js",
      "ui/tools.js",
      "ui/workflows.js",
      "ui/guide.js",
      "ui/adapter.js",
    ]
      .map(read)
      .join("\n"),
  );
const report = JSON.parse(read("design/CPU-CHECK.json"));
const messages = [],
  errors = [];
const observer = new VirtualConsole();
observer.on("jsdomError", (error) => errors.push(error));
const dom = new JSDOM(doc, {
  url: "https://adaptml.invalid/",
  runScripts: "dangerously",
  virtualConsole: observer,
  beforeParse(window) {
    window.TextEncoder = TextEncoder;
    window.ipc = { postMessage: (s) => messages.push(JSON.parse(s)) };
    window.ResizeObserver = class {
      observe() {}
    };
    window.matchMedia = () => ({ matches: false, addEventListener() {} });
    window.requestAnimationFrame = () => 1;
    window.HTMLCanvasElement.prototype.getContext = () => ({});
    window.HTMLDialogElement.prototype.showModal = function () {
      this.open = true;
    };
    window.HTMLDialogElement.prototype.close = function () {
      this.open = false;
    };
  },
});
const w = dom.window,
  $ = (id) => w.document.getElementById(id);
const receive = (event, data) => w.receive({ event, data });
assert.equal(
  errors.length,
  0,
  errors.map((e) => e.stack + "\n" + e.cause?.stack).join("\n"),
);
assert.deepEqual(messages.shift(), { type: "init" });
assert.equal($("startup").hidden, false);
receive("status", { loaded: false, busy: false, message: "Ready" });
$("startup-open-project").click();
assert.deepEqual(messages.pop(), { type: "browse_startup_project" });
receive("startup_projects", [
  {
    path: "D:/projects/Smart-Home.aml",
    name: "Smart home",
    description: "Python simulator",
    kind: "home",
  },
]);
assert.equal($("startup-project-filter"), null);
$("startup-project-library").querySelector("button").click();
assert.deepEqual(messages.pop(), {
  type: "select_startup_project",
  path: "D:/projects/Smart-Home.aml",
});
receive("startup_project", { path: "D:/projects/Smart-Home.aml" });
assert.equal($("startup-project-selection").hidden, false);
receive("status", { loaded: false, busy: true, message: "Loading" });
assert.equal($("startup-open-project").disabled, true);
assert.equal(
  $("startup-project-library").querySelector("button").disabled,
  true,
);
receive("startup_selection", {
  path: "D:/models/Qwen",
  name: "Qwen",
  architecture: "qwen2",
  layers: 24,
  width: 896,
  bytes: 1000,
  files: 1,
  research: true,
});
receive("status", { loaded: false, busy: false, message: "Ready" });
assert.equal($("startup-path").value, "D:/models/Qwen");
assert.equal(messages.length, 0); // The backend handles loading after inspection.
receive("startup_selection", {
  path: "D:/models/Pythia",
  name: "Pythia",
  architecture: "gpt_neox",
  layers: 6,
  width: 512,
  bytes: 1000,
  files: 1,
  research: false,
});
$("startup-clear-project").click();
assert.deepEqual(messages.pop(), { type: "clear_startup_project" });
receive("startup_project", null);
assert.equal($("startup-project-selection").hidden, true);
receive("startup_selection", null);
receive("compute_devices", {
  items: [
    { id: "cpu", label: "CPU" },
    { id: "cuda:0", label: "GPU 0 · Test GPU" },
  ],
  selected: "cuda:0",
});
assert.equal($("startup-device").value, "cuda:0");
$("startup-device").value = "cpu";
$("startup-device").dispatchEvent(new w.Event("change"));
assert.deepEqual(messages.pop(), { type: "select_device", device: "cpu" });
receive("status", { message: "No model selected", loaded: false, busy: false });
assert.equal($("startup").classList.contains("startup-error"), false);
assert.equal(messages.length, 0);
$("startup-browse").click();
assert.deepEqual(messages.pop(), { type: "browse_startup_model" });
assert.equal($("startup-hub").hidden, false);
assert.equal($("startup-local").hidden, false);
receive("startup_library", [
  {
    name: "Pythia",
    path: "D:/models/pythia",
    architecture: "gpt_neox",
    bytes: 1000,
  },
]);
$("startup-library").querySelector("button").click();
assert.deepEqual(messages.pop(), {
  type: "select_local_model",
  path: "D:/models/pythia",
});
w.document.querySelector('[data-repo="EleutherAI/pythia-70m"]').click();
assert.equal($("startup-repo").value, "EleutherAI/pythia-70m");
assert.equal(messages.length, 0);
$("startup-repo").value = "not a model ID";
$("startup-download").click();
assert.equal(messages.length, 0);
$("startup-repo").value = "EleutherAI/pythia-70m";
$("startup-download").click();
assert.deepEqual(messages.pop(), {
  type: "download_model",
  repo: "EleutherAI/pythia-70m",
});
assert.equal($("startup-download").disabled, true);
receive("status", { message: "Download complete", loaded: false, busy: false });
receive("startup_selection", {
  path: "D:/models/SmolLM2/model.safetensors",
  name: "SmolLM2",
  architecture: "llama",
  layers: 30,
  width: 576,
  bytes: 270000000,
  files: 1,
  backend: "CPU",
});
assert.equal(messages.length, 0); // No second UI command is needed.
receive("status", {
  message: "Файл весов недоступен",
  loaded: false,
  busy: false,
  error: true,
});
assert.equal($("startup-message").textContent, "Файл весов недоступен");
receive("startup_selection", null);
assert.equal($("startup-path").value, "");
receive("status", { message: "Загрузка весов", loaded: false, busy: true });
assert.equal($("startup-browse").disabled, true);
assert.equal($("startup-device").disabled, true);
assert.equal($("startup-track").hidden, false);
assert.equal($("startup").hidden, false);
receive("model", {
  name: "Qwen2.5-0.5B",
  width: 896,
  layers: 24,
  target_layer: 14,
  backend: "CPU",
  concepts: ["Поэтичность"],
});
receive("status", { message: "Ready", loaded: true, busy: false });
assert.equal($("startup").hidden, true);
assert.equal($("workspace").inert, false);
receive("status", { message: "Обычная генерация", loaded: true, busy: true });
assert.equal($("startup").hidden, true);
receive("status", { message: "Ready", loaded: true, busy: false });
assert.equal($("run-a").textContent.trim(), "Run Base");
assert.equal($("run-b").textContent.trim(), "Run Edited");
assert.equal(
  w.getComputedStyle(w.document.querySelector(".plot-footer")).display,
  "flex",
);
for (const id of ["chat-tokens", "boost-selection", "clear-boost"]) {
  const glyph = $(id)
    .querySelector('svg[aria-hidden="true"] use')
    ?.getAttribute("href");
  assert.equal($(glyph.slice(1)).localName, "symbol");
}
assert.deepEqual(
  [...$("comparison-mode").options].map((option) => option.text),
  ["Compare Base / Edited", "A · Base model", "B · Edited run"],
);
for (const [id, glyph] of Object.entries({
  "run-a": "play",
  "debug-pause": "pause",
  cancel: "stop",
  "debug-restart": "restart",
  "debug-layer": "step-layer",
  "debug-into": "step-into",
  "debug-token": "step-token",
})) {
  const control = $(id);
  assert(
    control.querySelector(`svg[aria-hidden="true"] use[href="#${glyph}"]`),
  );
  assert.equal($(glyph).localName, "symbol");
  if (id !== "run-a") {
    assert(control.getAttribute("aria-label"));
    assert(control.title);
    assert.equal(control.textContent.trim(), "");
  }
}
for (const name of ["file", "model", "view", "help"]) {
  w.document.querySelector('[data-menu="' + name + '"]').click();
  const menu = w.document.querySelector(".menu-pop");
  assert(menu);
  assert(menu.querySelectorAll("button").length > 0);
  assert(
    [...menu.querySelectorAll("button")].every((b) =>
      b.querySelector(".menu-icon svg use"),
    ),
  );
  assert.doesNotMatch(menu.textContent, /theme|тема/iu);
}
w.document.body.click();
receive("layout", {
  research_layout_version: 1,
  inspector_left: true,
  inspector_visible: true,
  right: 300,
});
assert.equal($("workspace").classList.contains("inspector-left"), true);
assert.equal($("inspector").hidden, false);
assert.equal($("inspector").hidden, false);
receive("layout", {
  prompt_height: 130,
  tokens_height: 110,
  workflow: 300,
  tokens_hidden: true,
  dock_visible: true,
});
assert.equal($("workspace").style.getPropertyValue("--prompt-height"), "130px");
assert.equal($("tokens-content").hidden, true);
assert.equal($("dock-content").hidden, false);
w.document.querySelector('[data-fold="tokens-content"]').click();
assert.equal($("tokens-content").hidden, false);
assert.equal(messages.pop().layout.tokens_hidden, false);
$("toggle-dock").click();
assert.equal($("dock-content").hidden, true);
assert.equal(messages.pop().layout.dock_visible, false);
w.eval("toggleExplorer()");
assert.equal($("workspace").classList.contains("no-explorer"), true);
assert.equal(messages.pop().layout.explorer_hidden, true);
$("prompt-editor").getBoundingClientRect = () => ({ height: 130 });
$("prompt-split").dispatchEvent(
  new w.KeyboardEvent("keydown", { key: "ArrowDown", cancelable: true }),
);
assert.equal($("workspace").style.getPropertyValue("--prompt-height"), "138px");
assert.equal(messages.pop().layout.prompt_height, 138);
assert.equal(
  $("plot").dispatchEvent(
    new w.WheelEvent("wheel", { deltaY: 100, cancelable: true }),
  ),
  true,
);
assert.equal(
  $("plot").dispatchEvent(
    new w.WheelEvent("wheel", { deltaY: 100, ctrlKey: true, cancelable: true }),
  ),
  false,
);
receive("layout", {});
assert.equal($("workspace").classList.contains("inspector-left"), false);
assert.equal($("workspace").style.getPropertyValue("--prompt-height"), "");
receive("prompt", { text: "Привет, мир!" });
receive("tokens", {
  prompt: "Привет, мир!",
  items: report.russian_tokens,
  formatted: false,
});
assert.equal($("input-tokens").querySelectorAll("button").length, 6);
assert.match($("input-tokens").querySelector("button").title, /53645/u);
$("input-tokens").querySelectorAll("button")[5].click();
assert.deepEqual(messages.pop(), {
  type: "select_input",
  prompt: "Привет, мир!",
  formatted: false,
  index: 5,
  start: 20,
  end: 21,
});
assert.equal($("prompt").selectionStart, 11);
const tab = (name) => w.document.querySelector('[data-tab="' + name + '"]');
$("show-attention").click();
assert($("console").contains($("prompt")));
assert($("inspector").contains($("generation-toolbar")));
assert($("run-a").parentElement.contains($("run-b")));
const temp = $("sampling-temperature");
temp.value = "0.7";
temp.dispatchEvent(new w.Event("change"));
const seed = w.document.querySelector('[data-sampling="seed"]');
seed.value = "123";
seed.dispatchEvent(new w.Event("change"));
$("max-tokens").value = "32";
tab("console").click();
assert.equal(tab("prompt"), null);
assert(!$("console").hidden);
assert.equal(w.getComputedStyle($("tokenize").parentElement).display, "flex");
assert.notEqual(w.getComputedStyle($("activation-card")).display, "none");
w.eval('pickTab("prompt")');
assert.equal(w.eval("state.tab"), "console");
w.eval("focusGeneration()");
assert.equal(w.document.activeElement, temp);
assert.equal($("modal").open, false);
$("chat-tokens").click();
assert.deepEqual(messages.pop(), {
  type: "tokenize",
  prompt: "Привет, мир!",
  formatted: true,
});
receive("tokens", {
  prompt: "Привет, мир!",
  items: report.russian_tokens,
  formatted: true,
});
assert.equal($("chat-tokens").getAttribute("aria-pressed"), "true");
$("prompt").setSelectionRange(0, 6);
$("prompt").dispatchEvent(new w.Event("selectionchange"));
assert.equal($("boost-selection").disabled, false);
$("boost-selection").click();
assert.equal($("clear-boost").disabled, false);
tab("console").click();
$("run-a").click();
const run = messages.pop();
assert.equal(run.type, "run");
assert.equal(run.slot, 0);
assert.equal(run.settings.layer, 14);
assert.equal(run.settings.inspect_prompt, true);
assert.equal(run.settings.max_tokens, 32);
assert.equal(run.settings.sampling.temperature, 0.7);
assert.equal(run.settings.sampling.seed, 123);
assert.match($("tree").textContent, /Layer 14/u);
receive("paused", {
  cause: "Точка останова",
  location: { step: 0, token_position: 31, layer: 14, stage: "output" },
  values: [1, 2],
  emitted: null,
});
assert.equal($("run-a").textContent.trim(), "Continue");
assert.equal($("debug-layer").disabled, false);
for (const [id, command] of [
  ["debug-layer", "layer"],
  ["debug-into", "into"],
  ["debug-token", "token"],
]) {
  $(id).click();
  assert.deepEqual(messages.pop(), { type: "debug", command });
}
receive("debug_running", { active: true });
assert.equal($("debug-layer").disabled, true);
receive("status", { message: "Running", loaded: true, busy: true });
$("debug-pause").click();
assert.deepEqual(messages.pop(), { type: "debug", command: "pause" });
$("cancel").click();
assert.deepEqual(messages.pop(), { type: "cancel" });
receive("status", { message: "Ready", loaded: true, busy: false });
const item = { id: 59604, piece: "Paris", margin: 2, entropy: 1 };
const a = {
  prompt: report.prompt,
  text: report.answer,
  elapsed_ms: report.elapsed_ms,
  first_token_ms: report.first_token_ms,
  strength: 0,
  steps: [item],
};
receive("view", {
  runs: [a, { ...a, strength: 1.5 }],
  layer: 14,
  focus: 0,
  lens: [[], []],
  a: [],
  b: [],
  metrics: [1, 0],
  current: { kind: "decode", token: item, index: 0 },
  difference: null,
  can_lens: true,
  same_prefix: true,
  same_input: true,
  explained: [0.7, 0.2, 0.1],
  branches: [{ id: 1, name: "Branch demo", steps: 1 }],
});
$("debug-restart").click();
assert.deepEqual(messages.pop(), { type: "replay" });
assert.equal($("results").querySelectorAll(".answer button").length, 2);
const pairLabels = ["A · Base model", "B · Edited run · Steering +1.5"];
assert.deepEqual(
  [...$("results").querySelectorAll("h3")].map((h) => h.textContent),
  pairLabels,
);
assert.deepEqual(
  [...$("runs").querySelectorAll(".run-row:not(.branch-row)")].map(
    (row) => row.textContent,
  ),
  pairLabels,
);
assert.equal($("legend-b").textContent, pairLabels[1]);
assert.equal($("cosine").textContent, "1.0000");
$("runs").querySelector(".branch-row").click();
assert.deepEqual(messages.pop(), { type: "checkout", id: 1 });
$("find-difference").click();
assert.deepEqual(messages.pop(), { type: "first_difference" });
$("run-b").click();
const edited = messages.pop();
assert.equal(edited.slot, 1);
assert.deepEqual(edited.settings.boost_bytes, [0, 12]);
$("clear-boost").click();
assert.equal($("clear-boost").disabled, true);
receive("settings", {
  ...edited.settings,
  max_tokens: 18,
  sampling: { ...edited.settings.sampling, temperature: 0.25, seed: 42 },
});
assert.equal($("max-tokens").value, "18");
assert.equal(temp.value, "0.25");
seed.value = "4294967296";
seed.dispatchEvent(new w.Event("change"));
assert.equal(seed.value, "42");
$("show-attention").click();
assert.equal($("attention").hidden, false);
$("attention-load").click();
assert.deepEqual(messages.pop(), { type: "attention" });

assert.equal($("knowledge-pane").hidden, true);
$("knowledge-toggle").click();
assert.equal(messages.pop().type, "python_workflow");
receive("knowledge_open", null);
assert.equal($("knowledge-pane").hidden, false);
assert.equal($("workspace").classList.contains("knowledge-open"), true);
assert.equal(w.document.querySelectorAll("[data-flow-kind]").length, 0);
assert.ok($("wf-python-source"));
const trainingMethod = $("wf-python-quantization");
assert.deepEqual(
  [...trainingMethod.options].map((option) => option.value),
  ["none", "nf4"],
);
trainingMethod.value = "nf4";
trainingMethod.dispatchEvent(new w.Event("input"));
const qloraPreview = messages.pop();
assert.equal(qloraPreview.type, "python_workflow");
assert.equal(qloraPreview.settings.quantization, "nf4");
trainingMethod.value = "none";
trainingMethod.dispatchEvent(new w.Event("input"));
messages.pop();
assert.equal($("toggle-explorer").getAttribute("aria-pressed"), "false");
assert.equal($("knowledge-toggle").getAttribute("aria-pressed"), "true");
assert.equal($("toggle-inspector"), null);
const fb = (label) =>
  [...$("knowledge-pane").querySelectorAll("button")].find(
    (b) => b.textContent === label,
  );
const task = {
  instructions: "Extract name",
  schema: {
    type: "object",
    properties: { name: { type: "string" } },
    required: ["name"],
    additionalProperties: false,
  },
  format: "json",
  rules: { contains: [], excludes: [], max_chars: null },
  cases: [
    { input: "Ann", expected: { name: "Ann" }, split: "test", group: "" },
  ],
  history: [],
  reports: [],
  step: "setup",
  draft: "Name: Ann",
  revision: "rev1",
  adapter: null,
};
const project = {
  name: "Four workflows",
  goal: "Test",
  available: true,
  documents: [{ name: "Manual.pdf", sha256: "doc", pages: 3 }],
  retrieval: { chunk_words: 80, overlap: 10, top_k: 2, context_tokens: 300 },
  dataset: { counts: [2, 1, 2] },
  workflows: {
    active: "documents",
    tasks: {
      structured: task,
      tools: { ...task },
      behavior: { ...task, format: "text", cases: [] },
    },
    document_history: [],
    document_step: "documents",
  },
};
receive("knowledge", project);
fb("Current AML project").click();
assert.match($("knowledge-body").textContent, /Manual.pdf/);
assert.equal($("prompt").value, "Привет, мир!");
fb("Manual.pdf · 3 pages").click();
assert.deepEqual(messages.pop(), {
  type: "knowledge_page",
  sha256: "doc",
  page: 1,
});
receive("knowledge_page", {
  name: "Manual.pdf",
  sha256: "doc",
  count: 3,
  page: { number: 1, text: "F2 means clean the filter." },
});
assert.match($("knowledge-body").textContent, /F2 means clean the filter/);
assert.equal($("modal").open, false);
receive("knowledge", {
  ...project,
  workflows: { ...project.workflows, document_step: "chat" },
});
w.document.querySelector('[aria-label="Document question"]').value =
  "What is F2?";
fb("Ask").click();
assert.deepEqual(messages.pop(), {
  type: "workflow",
  operation: "document_ask",
  data: { kind: "documents", question: "What is F2?", adapted: false },
});
receive("knowledge", {
  ...project,
  workflows: { ...project.workflows, active: "structured" },
});
assert.match($("knowledge-body").textContent, /Output JSON Schema/);
const input = w.document.querySelector('[aria-label="Task instructions"]');
input.value = "Keep my draft";
input.dispatchEvent(new w.Event("input"));
receive("status", { loaded: true, busy: true, message: "Working" });
assert.equal(fb("Save requirements").disabled, true);
receive("status", { loaded: true, busy: false, message: "Ready" });
assert.equal(
  w.document.querySelector('[aria-label="Task instructions"]').value,
  "Keep my draft",
);
receive("knowledge", {
  ...project,
  workflows: {
    ...project.workflows,
    active: "tools",
    tasks: {
      ...project.workflows.tasks,
      tools: { ...task, step: "playground" },
    },
  },
});
assert.equal(fb("Execute"), undefined);
assert.equal(fb("Add Python file…"), undefined);
fb("Generate").click();
assert.deepEqual(messages.pop(), {
  type: "workflow",
  operation: "run",
  data: { kind: "tools", input: "Name: Ann", adapted: false },
});
const raw = "<tool_call>{broken}</tool_call><|im_end|>";
receive("knowledge", {
  ...project,
  workflows: {
    ...project.workflows,
    active: "tools",
    tasks: {
      ...project.workflows.tasks,
      tools: {
        ...task,
        step: "playground",
        history: [{ input: "Ann", raw, format_ok: false }],
      },
    },
  },
});
assert(
  [...$("knowledge-body").querySelectorAll("pre")].some(
    (p) => p.textContent === raw,
  ),
);
assert.match($("knowledge-body").textContent, /Format invalid/);
assert.equal($("fw-stop").hidden, true);
fb("Correct / add to training").click();
const scenarioInput = w.document.querySelector(
  '[aria-label="Scenario request"]',
);
const scenarioExpected = w.document.querySelector(
  '[aria-label="Expected output"]',
);
scenarioInput.value = "Keep this request";
scenarioExpected.value = "{broken";
[...$("modal-body").querySelectorAll("button")]
  .find((b) => b.textContent === "Save scenario")
  .click();
assert.equal($("modal").open, true);
assert.equal(scenarioInput.value, "Keep this request");
assert.equal(scenarioExpected.value, "{broken");
assert.match($("fw-dialog-error").textContent, /JSON/);
w.eval("closeModal()");
const nextStep = w.document.querySelector('[data-flow-step="evaluate"]');
nextStep.click();
assert.equal(
  w.document.querySelector(".fw-main h1").firstChild.textContent,
  "Exam and export",
);
assert.equal(
  w.document.querySelector('[aria-current="step"]').dataset.flowStep,
  "evaluate",
);
assert.equal($("tool-studio").hidden, true);
$("toggle-explorer").click();
assert.equal($("knowledge-pane").hidden, true);
assert.equal($("workspace").classList.contains("knowledge-open"), false);
assert.equal($("toggle-explorer").getAttribute("aria-pressed"), "true");
w.eval("setInspector(false);toggleInspector()");
$("knowledge-toggle").click();
assert.equal($("knowledge-pane").hidden, false);
fb("Current AML project").click();
assert.equal($("knowledge-toggle").getAttribute("aria-pressed"), "true");
$("knowledge-toggle").click();
assert.equal($("knowledge-pane").hidden, false);
fb("Current AML project").click();
$("toggle-explorer").click();
assert.equal($("inspector").hidden, false);
assert.equal($("prompt").value, "Привет, мир!");
receive("knowledge", {
  ...project,
  workflows: {
    ...project.workflows,
    active: "behavior",
    tasks: {
      ...project.workflows.tasks,
      behavior: {
        ...task,
        format: "text",
        step: "evaluate",
        reports: [
          {
            metric_version: "adaptml-contract-v2",
            revision: "rev1",
            adapter: null,
            split: "test",
            rows: [
              {
                input: "Hi",
                expected: "Hello",
                base: {
                  raw: "Hello",
                  pass: null,
                  format_ok: true,
                  rules_ok: true,
                },
              },
            ],
          },
        ],
      },
    },
  },
});
assert.match($("knowledge-body").textContent, /Review required/);
fb("Accept").click();
assert.deepEqual(messages.pop(), {
  type: "workflow",
  operation: "review",
  data: {
    kind: "behavior",
    report: 0,
    row: 0,
    version: "base",
    accepted: true,
  },
});
receive("runtime_capabilities", { research: false });
receive("status", { message: "Ready", loaded: true, busy: false });
assert.equal($("run-b").disabled, true);
assert.equal($("run-a").disabled, false);
receive("external_output", {
  text: "A generated answer",
  tokens: 4,
  elapsed_ms: 100,
});
assert.match($("results").textContent, /A generated answer/);
assert.equal(
  w.eval(
    'fReportState({metric_version:"adaptml-contract-v1",rows:[{base:{pass:true}}]})',
  ),
  "Recheck required",
);
assert.equal(
  w.eval(
    'fReportState({metric_version:"adaptml-contract-v2",rows:[{base:{pass:true}}]})',
  ),
  "Checks passed",
);
// Application menus: stable modes, correct destinations, guards and keyboard access.
w.eval('uiSetLanguage("en");state.research=true');
const menuNames = () =>
  [...w.document.querySelectorAll("[data-menu]")].map((b) => b.dataset.menu);
const chartHome = $("activation-card").parentNode,
  originalCanvas = $("plot");
$("expand-plot").click();
assert.equal($("plot-expanded").open, true);
assert.equal($("activation-card").parentNode, $("plot-expanded"));
assert.equal($("plot"), originalCanvas);
assert.equal($("expand-plot").getAttribute("aria-expanded"), "true");
$("plot-expanded").dispatchEvent(new w.Event("cancel", { cancelable: true }));
assert.equal($("plot-expanded").open, false);
assert.equal($("activation-card").parentNode, chartHome);
assert.equal($("plot"), originalCanvas);
assert.equal($("expand-plot").getAttribute("aria-expanded"), "false");
$("expand-plot").click();
$("expand-plot").click();
assert.equal($("activation-card").parentNode, chartHome);
assert.deepEqual(menuNames(), ["file", "model", "view", "help"]);
const openMenu = (name) => {
  if (name === "experiment") {
    w.eval("closeModal();showResearch()");
    w.eval("focusGeneration()");
    return;
  }
  w.document.body.click();
  w.document.querySelector(`[data-menu="${name}"]`).click();
};
const command = (label, root = w.document) =>
  [...root.querySelectorAll("[data-command]")].find(
    (b) => b.dataset.command === label,
  );
const navText = w.document.querySelector(".debugbar").textContent;
$("toggle-explorer").click();
const hiddenLayers = $("workspace").classList.contains("no-explorer");
$("toggle-explorer").click();
assert.equal($("workspace").classList.contains("no-explorer"), hiddenLayers);
$("knowledge-toggle").click();
$("knowledge-toggle").click();
assert.equal($("knowledge-pane").hidden, false);
fb("Current AML project").click();
assert.equal(w.document.querySelector(".debugbar").textContent, navText);
assert.deepEqual(
  [...w.document.querySelectorAll(".pane-controls button")].map((b) => b.id),
  ["knowledge-toggle", "toggle-explorer"],
);
assert.equal($("fw-project-toolbar").querySelectorAll("button").length, 0);
w.eval("focusGeneration()");
assert.equal($("knowledge-pane").hidden, true);
assert.equal(w.document.activeElement.id, "sampling-temperature");
$("knowledge-toggle").click();
const beforeF5 = messages.length;
w.document.dispatchEvent(new w.KeyboardEvent("keydown", { key: "F5" }));
assert.equal(messages.length, beforeF5);
w.eval("showResearch()");
$("open-weights").click();
assert.equal($("knowledge-pane").hidden, true);
assert.equal(messages.at(-1).type, "open_weights");
openMenu("file");
command("Save project as…").click();
assert.equal(messages.at(-1).type, "save_runs");
openMenu("file");
command("Open project…").click();
assert.equal(messages.at(-1).type, "open_runs");
openMenu("file");
assert(!command("Import…"));
assert(!command("Export…"));
openMenu("model");
command("Model information").click();
assert.match($("modal-body").textContent, /Backend/);
w.eval("closeModal()");
openMenu("help");
command("About AdaptML").click();
assert.match($("modal-body").textContent, /does not execute tools/);
w.eval("closeModal()");
receive("status", { loaded: true, busy: true, message: "Working" });
openMenu("file");
assert.equal(command("Open project…").disabled, true);
assert.match(command("Open project…").textContent, /Wait for/);
receive("status", { loaded: true, busy: false, message: "Ready" });
w.eval("state.view.runs=[null,null]");
openMenu("experiment");
$("research-panel").querySelector('[data-group="comparison"]').open = true;
assert.equal(
  command("Find First Divergence", $("research-panel")).disabled,
  true,
);
assert.match($("research-panel").textContent, /Generate both A and B/);
w.eval("closeModal()");
openMenu("view");
command("Research panels…").click();
command("Show Output A/B", w.document.querySelector(".submenu")).click();
assert.equal($("knowledge-pane").hidden, true);
assert.equal($("dock-content").hidden, false);
openMenu("file");
const fileTrigger = w.document.querySelector('[data-menu="file"]');
fileTrigger.dispatchEvent(
  new w.KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
);
assert.equal(w.document.activeElement.dataset.command, "New project…");
w.document.activeElement.dispatchEvent(
  new w.KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
);
assert.equal(w.document.activeElement.dataset.command, "Open project…");
w.document.activeElement.dispatchEvent(
  new w.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
);
assert.equal(w.document.querySelector(".menu-pop"), null);
assert.equal(w.document.activeElement, fileTrigger);
openMenu("help");
assert.equal(command("Find command…"), undefined);
for (const name of menuNames()) {
  openMenu(name);
  for (const use of w.document.querySelectorAll(".menu-pop use"))
    assert(w.document.querySelector(use.getAttribute("href")));
}
w.document.body.click();
w.eval('uiSetLanguage("en")');
// Every top-level command resolves to a visible destination or the expected IPC.
for (const [menu, label, title] of [
  ["file", "New project…", "New project"],
  ["experiment", "Experiment Script", "Experiment Script"],
  ["help", "Getting started", "Getting started"],
  ["help", "Keyboard Shortcuts", "Keyboard shortcuts"],
]) {
  openMenu(menu);
  command(label).click();
  assert.equal($("modal").open, true, label);
  assert($("modal-body").childElementCount > 0, label);
  w.eval("closeModal()");
}
openMenu("model");
command("Switch model…").click();
assert.equal(messages.at(-1).type, "open_model");
receive("model_picker", null);
assert.equal($("switch-model-dialog").open, true);
assert.equal($("startup").hidden, false);
receive("status", { message: "Checking", loaded: true, busy: true });
receive("status", {
  message: "Invalid model",
  loaded: true,
  busy: false,
  error: true,
});
assert.equal($("startup").hidden, false);
$("startup-back").click();
assert.equal($("switch-model-dialog").open, false);
assert.equal($("startup").hidden, true);

w.eval('state.view.runs=[null,{steps:[{id:1}],prompt:"B"}];state.view.focus=1');
openMenu("experiment");
$("research-panel").querySelector('[data-group="comparison"]').open = true;
assert.equal(
  command("Compare on A’s Tokens", $("research-panel")).disabled,
  true,
);
w.eval("closeModal()");
w.eval('state.view.runs=[{steps:[{id:1}],prompt:"A"},null];state.view.focus=0');
openMenu("experiment");
$("research-panel").querySelector('[data-group="comparison"]').open = true;
assert.equal(
  command("Compare on A’s Tokens", $("research-panel")).disabled,
  false,
);
command("Compare on A’s Tokens", $("research-panel")).click();
assert.equal(messages.at(-1).type, "forced_comparison");
w.eval("state.view.runs=[null,null]");
assert.deepEqual(
  errors.map((x) => x.message),
  [],
);
// Localization keeps model bytes, user drafts and independent tests intact.
receive("runtime_capabilities", { research: true });
const wrong =
  '{"tool":"open_door","arguments":{"door_id":"entrance"}}<|im_end|>';
const corrected = { name: "open_door", arguments: { door_id: "entrance" } };
const badRun = {
  input: "Open entrance",
  raw: wrong,
  parsed: { tool: "open_door", arguments: { door_id: "entrance" } },
  format_ok: true,
  schema_ok: false,
  error: "Value does not match oneOf",
  suggestion: corrected,
  diagnostics: [
    { code: "missing", path: "$.name" },
    { code: "unexpected", path: "$.tool" },
  ],
};
const toolTask = {
  ...task,
  step: "playground",
  draft: "Open entrance",
  cases: [
    {
      input: "Open entrance",
      expected: corrected,
      split: "test",
      group: "door-test",
    },
  ],
  history: [badRun],
};
receive("knowledge", {
  ...project,
  workflows: {
    ...project.workflows,
    active: "tools",
    tasks: { ...project.workflows.tasks, tools: toolTask },
  },
});
if ($("wf-python-source")) fb("Current AML project").click();
const requestNode = w.document.querySelector('[aria-label="Workflow request"]');
requestNode.value = "Generate";
requestNode.dispatchEvent(new w.Event("input"));
w.document.querySelector('[data-language="ru"]').click();
assert.equal(w.document.documentElement.lang, "ru");
assert.equal($("research-actions"), null);
assert.equal(requestNode.value, "Generate");
assert.match($("knowledge-body").textContent, /Контракт требует поле name/);
assert(
  [...$("knowledge-body").querySelectorAll("pre")].some(
    (p) => p.textContent === wrong,
  ),
);
assert.equal($("prompt").value, "Привет, мир!");
assert.equal(w.localStorage.getItem("adaptml-language"), "ru");
assert.equal(messages.at(-1).type, "ui_language");
const help = w.document.querySelector(".fw-main h1 .ui-help-button");
help.focus();
assert.match($("ui-help-popup").textContent, /без изменения весов/);
w.document.dispatchEvent(new w.KeyboardEvent("keydown", { key: "Escape" }));
assert.equal($("ui-help-popup"), null);
w.document.querySelector('[data-language="en"]').click();
assert.equal(requestNode.value, "Generate");
fb("Review corrected example").click();
assert.match($("modal-body").textContent, /original check stays unchanged/);
const correctionInput = w.document.querySelector(
    '[aria-label="Scenario request"]',
  ),
  correctionOutput = w.document.querySelector('[aria-label="Expected output"]');
assert.equal(correctionInput.value, "");
assert.deepEqual(JSON.parse(correctionOutput.value), corrected);
correctionInput.value = "Please unlock the entrance";
w.eval('uiSetLanguage("ru")');
assert.equal(correctionInput.value, "Please unlock the entrance");
assert.deepEqual(JSON.parse(correctionOutput.value), corrected);
w.eval('uiSetLanguage("en")');
[...$("modal-body").querySelectorAll("button")]
  .find((b) => b.textContent === "Save scenario")
  .click();
const saved = messages.at(-1);
assert.equal(saved.operation, "save");
assert.equal(saved.data.task.cases[0].split, "test");
assert.equal(saved.data.task.cases[0].input, "Open entrance");
assert.equal(saved.data.task.cases[1].split, "train");
assert.deepEqual(saved.data.task.cases[1].expected, corrected);
w.eval("closeModal()");
const tokenButton = w.eval('rawButton("Generate",()=>{})');
w.document.body.append(tokenButton);
w.eval('uiSetLanguage("ru")');
assert.equal(tokenButton.textContent, "Generate");
for (const kind of ["documents", "tools", "structured", "behavior"]) {
  for (const step of kind === "documents"
    ? ["documents", "search", "chat", "evaluate", "train", "export"]
    : ["setup", "scenarios", "playground", "evaluate", "train", "export"]) {
    receive("knowledge", {
      ...project,
      workflows: {
        ...project.workflows,
        active: kind,
        document_step: step,
        tasks: {
          ...project.workflows.tasks,
          [kind]: {
            ...(kind === "tools" ? toolTask : task),
            format: kind === "behavior" ? "text" : "json",
            step,
          },
        },
      },
    });
    assert(
      w.document.querySelector(".fw-main h1 .ui-help-button"),
      kind + " " + step + " has contextual help",
    );
    assert.equal(w.document.querySelectorAll("[data-flow-step]").length, 4);
    assert.equal(
      w.document.querySelector('[aria-current="step"]').dataset.flowStep,
      {
        documents: "scenarios",
        search: "scenarios",
        chat: "evaluate",
        playground: "evaluate",
        export: "evaluate",
      }[step] || step,
    );
    assert.equal(w.document.documentElement.lang, "ru");
  }
}
assert.deepEqual(
  errors.map((x) => x.message),
  [],
);
// PSI regressions: physical shortcuts, truthful coordinates, idle debugger and guards.
w.eval(
  'closeModal();uiSetLanguage("en");state.busy=false;state.loaded=true;state.research=true',
);
const paletteKey = new w.KeyboardEvent("keydown", {
  key: "З",
  code: "KeyP",
  ctrlKey: true,
  shiftKey: true,
  cancelable: true,
});
w.document.dispatchEvent(paletteKey);
assert(!paletteKey.defaultPrevented);
assert(!$("modal").open);
w.eval('closeModal();state.mode="dimensions";updatePlot()');
assert.match($("legend-a").textContent, /Non-negative/);
assert.match($("legend-b").textContent, /Negative/);
w.eval('uiSetLanguage("ru")');
assert.match($("legend-b").textContent, /Отрицательная/);
w.eval("state.view.runs=[null,null];state.view.current=null;state.paused=null");
receive("status", {
  loaded: true,
  busy: false,
  error: false,
  message: "Operation stopped. Previous completed runs are retained.",
});
assert($("attention-load").disabled);
assert(!$("debugger").textContent.includes("Model is running"));
assert.equal(w.eval("uiCountPages(1)"), "1 страница");
assert.equal(w.eval("uiCountPages(12)"), "12 страниц");
w.eval('uiSetLanguage("en")');
assert.equal(w.eval("uiCountPages(1)"), "1 page");
assert.deepEqual(
  errors.map((x) => x.message),
  [],
);

// Full four-step navigation and production IPC contracts for each task.
w.eval(
  'closeModal();uiSetLanguage("en");state.busy=false;state.loaded=true;state.research=true',
);
for (const kind of ["documents", "tools", "structured", "behavior"]) {
  const fullTask = {
    ...task,
    cases: ["train", "validation", "test"].map((split, i) => ({
      input: "Case " + i,
      expected: kind === "behavior" ? "Answer" : { name: "Ann" },
      split,
      group: "",
    })),
    step: "setup",
  };
  receive("knowledge", {
    ...project,
    gguf_ready: true,
    workflows: {
      ...project.workflows,
      active: kind,
      document_step: "setup",
      tasks: { ...project.workflows.tasks, [kind]: fullTask },
    },
  });
  assert.deepEqual(
    [...w.document.querySelectorAll("[data-flow-step]")].map(
      (b) => b.dataset.flowStep,
    ),
    ["setup", "scenarios", "train", "evaluate"],
  );
  for (const step of ["setup", "scenarios", "train", "evaluate"]) {
    w.document.querySelector(`[data-flow-step="${step}"]`).click();
    assert.equal(
      w.document.querySelector('[aria-current="step"]').dataset.flowStep,
      step,
    );
    if (step === "scenarios" && kind === "documents") {
      fb("Import JSONL…").click();
      assert.equal(messages.at(-1).type, "knowledge_import_dataset");
      assert(fb("Import document…"));
      assert(fb("Search"));
    }
    if (step === "train") {
      const methodSelect = $("training-method");
      assert.equal(methodSelect.value, "none");
      assert.deepEqual(
        [...methodSelect.options].map((o) => o.value),
        ["none", "nf4"],
      );
      methodSelect.value = "nf4";
      methodSelect.dispatchEvent(new w.Event("change"));
      assert.equal(w.eval("flow.trainingMethods[flow.kind]"), "nf4");
      methodSelect.value = "none";
      methodSelect.dispatchEvent(new w.Event("change"));
      const targetSelect = $("training-target");
      assert.deepEqual(
        [...targetSelect.options].map((o) => o.value),
        ["standard", "extended"],
      );
      targetSelect.value = "extended";
      targetSelect.dispatchEvent(new w.Event("change"));
      assert.equal(w.eval("flow.trainingScopes[flow.kind]"), "extended");
      targetSelect.value = "standard";
      targetSelect.dispatchEvent(new w.Event("change"));

      const params = [...w.document.querySelectorAll("details")].find(
        (d) =>
          d.querySelector("summary")?.textContent === "Training parameters",
      );
      assert(params && !params.open);
      fb("Train new adapter").click();
      fb("Train new adapter");
      [...$("modal-body").querySelectorAll("button")]
        .find((b) => b.textContent === "Start training")
        .click();
      assert.equal(
        messages.at(-1).type,
        kind === "documents" ? "knowledge_train" : "workflow",
      );
      if (kind !== "documents")
        assert.equal(messages.at(-1).operation, "train");
      const trainConfig =
        kind === "documents"
          ? messages.at(-1).config
          : messages.at(-1).data.config;
      assert.equal(trainConfig.quantization, "none");
      assert.equal(trainConfig.mode, "standard");
      assert(!$("fw-training-monitor").hidden);
      assert.match($("fw-training-monitor").textContent, /Starting training/);
      assert(fb("Train new adapter").disabled);
      const messageCount = messages.length;
      w.eval("fStartTraining({epochs:2},false)");
      assert.equal(messages.length, messageCount);
      receive("status", {
        loaded: true,
        busy: true,
        message: "Preparing training",
      });
      receive("knowledge_progress", {
        stage: "frozen features",
        done: 1,
        total: 5,
      });
      assert.equal($("fw-training-monitor").querySelector("progress").value, 1);
      receive("knowledge_progress", {
        stage: "LoRA standard epoch 1 loss=1.250000",
        done: 1,
        total: 2,
      });
      assert.match($("fw-training-monitor").textContent, /loss=1.250000/);
      receive("knowledge_progress", null);
      assert(w.eval("flow.training.active"));
      receive("status", {
        loaded: true,
        busy: false,
        error: false,
        message: "Workflow operation complete",
      });
      assert.match($("fw-training-monitor").textContent, /Adapter trained/);
      assert(!w.eval("flow.training.active"));
      assert(
        w.localStorage
          .getItem("adaptml-training-log")
          .includes("loss=1.250000"),
      );
      const validate =
        kind === "documents" ? fb("Run validation") : fb("Run baseline");
      validate.click();
      assert.equal(
        kind === "documents"
          ? messages.at(-1).split
          : messages.at(-1).data.split,
        "validation",
      );
    }
    if (step === "evaluate") {
      assert.equal(fb("Import JSONL…"), undefined);
      (kind === "documents"
        ? fb("Run evaluation")
        : fb("Run baseline")
      ).click();
      assert.equal(
        kind === "documents"
          ? messages.at(-1).split
          : messages.at(-1).data.split,
        "test",
      );
      w.eval('fStep("export")');
      const exportSection = [...w.document.querySelectorAll("details")].find(
        (d) => d.querySelector("summary")?.textContent === "Save and export",
      );
      assert(exportSection.open);
      fb("Export package…").click();
      assert.equal(messages.at(-1).operation, "export");
      fb("Save AML…").click();
      assert.equal(messages.at(-1).type, "save_runs");
    }
  }
}
assert.deepEqual(
  errors.map((x) => x.message),
  [],
);

// Errors before worker start and cancellation cannot be presented as success.
w.eval("fStartTraining({epochs:2,rank:4},false)");
receive("status", {
  loaded: true,
  busy: false,
  error: true,
  message: "Invalid dataset",
});
assert.match($("fw-training-monitor").textContent, /Training failed/);
assert.match($("fw-training-monitor").textContent, /Invalid dataset/);
w.eval("fStartTraining({epochs:2,rank:4},false)");
receive("status", { loaded: true, busy: true, message: "Training" });
receive("status", {
  loaded: true,
  busy: false,
  error: false,
  message: "Operation stopped. Previous completed runs are retained.",
});
assert.match($("fw-training-monitor").textContent, /Training stopped/);
const logBefore = w.eval("fTrainingText()");
receive("status", {
  loaded: true,
  busy: false,
  message: "Unrelated evaluation complete",
});
assert.equal(w.eval("fTrainingText()"), logBefore);
w.eval("fRestoreTraining();renderWorkflows(flow.project)");
assert.match($("fw-training-monitor").textContent, /Training stopped/);
// Active task LoRA is discoverable in the existing tree, with bounded pages.
receive("knowledge", {
  ...project,
  workflows: {
    ...project.workflows,
    active: "tools",
    tasks: {
      ...project.workflows.tasks,
      tools: { ...task, adapter: { rank: 4, fingerprint: "abc" } },
    },
  },
});
w.eval("showResearch()");
[...$("tree").querySelectorAll("button")]
  .find((b) => b.textContent.includes("lm_head.lora_A"))
  .click();
assert.deepEqual(messages.at(-1), {
  type: "workflow",
  operation: "adapter_matrix",
  data: { kind: "tools", matrix: "a", offset: 0 },
});
receive("adapter_matrix", {
  project: project.name,
  kind: "tools",
  matrix: "a",
  shape: [4, 896],
  dtype: "F32",
  offset: 0,
  total: 3584,
  data: [0.125, -0.25],
  fingerprint: "abc",
  scale: 1,
});
assert.match($("tensor-sample").textContent, /0.125/);
assert.match($("tensor-sample").textContent, /abc/);
const pageBefore = $("tensor-sample").textContent;
receive("adapter_matrix", {
  project: "Another project",
  kind: "tools",
  matrix: "a",
  shape: [1, 1],
  data: [999],
});
assert.equal($("tensor-sample").textContent, pageBefore);
receive("knowledge", project);
assert(!$("tree").textContent.includes("lm_head.lora_A"));
assert(!$("tensor-sample").textContent.includes("abc"));
assert.deepEqual(
  errors.map((x) => x.message),
  [],
);

// Shared prompt, run controls and captured-token selection stay available in Attention.
w.eval('showResearch();pickTab("attention")');
assert($("console").contains($("prompt")));
assert($("console").contains($("run-b")));
receive("view", {
  ...w.eval("state.view"),
  runs: [{ ...a, input_tokens: [{ id: 1, piece: "hello" }] }, a],
  focus: 0,
  current: { kind: "input", index: 0, token: { id: 1, piece: "hello" } },
  layer: 2,
});
$("attention-token").value = "decode:0";
$("attention-token").dispatchEvent(new w.Event("change"));
assert.deepEqual(messages.at(-1), {
  type: "choose",
  slot: 0,
  position: { kind: "decode", index: 0 },
});
$("attention-layer").value = "3";
$("attention-layer").dispatchEvent(new w.Event("change"));
assert.deepEqual(messages.at(-1), { type: "layer", index: 3 });
$("attention-run").value = "1";
$("attention-run").dispatchEvent(new w.Event("change"));
assert.deepEqual(messages.at(-1), { type: "focus_run", slot: 1 });
$("run-b").click();
assert.equal(messages.at(-1).type, "run");
assert.equal(messages.at(-1).slot, 1);
const sharedPrompt = $("prompt");
w.eval('pickTab("console")');
assert.equal($("prompt"), sharedPrompt);
assert($("console").contains(sharedPrompt));
// Docking persists, restores and resets without moving controls into separate copies.
w.eval(
  'movePanel("inspector","left");movePanel("activation","left");movePanel("dock","top");movePanel("experiments","top")',
);
const docking = messages.at(-1).layout;
assert(
  docking.inspector_left &&
    docking.activation_first &&
    docking.center_side_by_side &&
    docking.dock_top &&
    docking.experiments_first,
);
receive("layout", {});
assert(!$("workspace").classList.contains("dock-top"));
receive("layout", docking);
assert($("workspace").classList.contains("dock-top"));
w.eval("resetLayout()");
assert(!$("workspace").classList.contains("center-side-by-side"));
assert(!$("workspace").classList.contains("dock-top"));
// Recent and View children open on hover/keyboard without a modal.
receive("recent", { items: [{ name: "Phone demo", path: "D:/demo.aml" }] });
openMenu("file");
const recent = command("Recent projects…");
recent.dispatchEvent(new w.MouseEvent("mouseenter"));
assert(w.document.querySelector(".submenu"));
assert(!$("modal").open);
assert.equal(recent.getAttribute("aria-expanded"), "true");
recent.dispatchEvent(
  new w.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
);
assert.equal(w.document.activeElement.textContent.includes("Phone demo"), true);
w.document.activeElement.dispatchEvent(
  new w.KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }),
);
assert.equal(w.document.activeElement, recent);
assert(!w.document.querySelector(".submenu"));
recent.click();
w.document.querySelector(".submenu button").click();
assert.deepEqual(messages.at(-1), { type: "open_recent", index: 0 });
assert(!w.document.querySelector(".menu-pop"));
openMenu("view");
command("Research panels…").dispatchEvent(new w.MouseEvent("mouseenter"));
assert(w.document.querySelector(".submenu"));
assert(!$("modal").open);
w.eval("closeMenu()");
w.eval("focusGeneration()");
assert(!$("modal").open);
assert(!$("inspector").hidden);
$("options").click();
assert($("intervention-options").childElementCount > 0);
assert(!$("modal").open);
w.eval("shortcutsDialog()");
const shortcutSearch = $("modal-body").querySelector("input");
shortcutSearch.value = "F10";
shortcutSearch.dispatchEvent(new w.Event("input"));
assert.equal($("modal-body").querySelectorAll("kbd").length, 1);
w.eval("closeModal();gettingStarted()");
assert.equal($("modal-body").querySelectorAll("ol").length, 4);
w.eval("closeModal();newProjectDialog()");
const projectName = $("new-project-name");
projectName.value = " ";
projectName.dispatchEvent(new w.Event("input"));
assert($("modal-body").querySelector(".primary").disabled);
w.eval("closeModal()");
assert.deepEqual(
  errors.map((x) => x.message),
  [],
);
assert.equal(w.document.title, "AdaptML");
w.eval('closeModal();showResearch();applyLayout({});pickTab("console")');
assert($("inspector").hidden);
assert(!$("workspace").classList.contains("inspector-left"));
assert(!w.document.querySelector('[data-tab="attention"]'));
assert($("inspector").contains($("sampling-temperature")));
assert($("console").contains($("chat-tokens")));
const editor = $("prompt");
editor.value = "Keep this prompt";
$("show-attention").click();
assert.equal($("show-attention").getAttribute("aria-selected"), "true");
assert(!$("attention").hidden);
assert($("activation-view").hidden);
assert.equal($("prompt"), editor);
$("show-activations").click();
assert.equal($("show-activations").getAttribute("aria-selected"), "true");
assert(!$("activation-view").hidden);
assert($("attention").hidden);
assert.equal(editor.value, "Keep this prompt");
w.eval("applyLayout({research_layout_version:1,inspector_visible:false})");
assert($("inspector").hidden);
w.eval("focusGeneration()");
assert(!$("inspector").hidden);
for (const id of [
  "open-prompt",
  "save-prompt",
  "focus-generation",
  "expand-prompt",
  "research-actions",
])
  assert.equal($(id), null);
assert.equal($("tokenize").parentElement, $("research-toolbar"));
assert.equal($("inspect"), null);
assert.equal(w.getComputedStyle($("research-toolbar")).flexWrap, "nowrap");

assert($("research-toolbar").closest(".prompt-actions"));
for (const lang of ["ru", "en", "ru"]) {
  w.eval(`uiSetLanguage("${lang}")`);
  assert.equal(
    w.document.querySelector('label[for="strength"]').textContent,
    lang === "ru" ? "Сила воздействия" : "Steering",
  );
  assert.equal(
    w.document.querySelector("#show-attention").textContent,
    lang === "ru" ? "Внимание" : "Attention",
  );
  assert.equal($("prompt").value, "Keep this prompt");
}
setImmediate(() => dom.window.close());
console.log(
  "Pass: Explorer regression checks, four workflows, pane restoration, raw output, schema UI, scenario actions and explicit review.",
);
