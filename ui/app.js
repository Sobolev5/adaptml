"use strict";
const $ = (id) => document.getElementById(id);
const prompt = $("prompt");
const send = (type, args = {}) =>
  window.ipc.postMessage(JSON.stringify({ type, ...args }));
const elem = (tag, text, cls) => {
  const a = document.createElement(tag);
  if (text != null) a.textContent = text;
  if (cls) a.className = cls;
  return a;
};
const icon = (name, cls) => {
  const a = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(a.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  if (cls) a.setAttribute("class", cls);
  a.append(use);
  return a;
};
const rawButton = (text, action, cls) => {
  const b = elem("button", text, cls);
  b.type = "button";
  b.onclick = action;
  return b;
};
const button = (text, action, cls) => {
  const b = rawButton(text, action, cls);
  uiLabel(b, text);
  uiTip(b, text);
  return b;
};
const fixed = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "—");
const signed = (v, d = 1) => (v >= 0 ? "+" : "") + fixed(v, d);
const runNames = ["A · Base model", "B · Edited run"];
function runLabel(slot, run) {
  return (
    uiT(runNames[slot]) +
    (slot === 1 && run?.strength
      ? " · " + uiT("Steering") + " " + signed(run.strength)
      : "")
  );
}
const pieces = (s) =>
  String(s ?? "")
    .replaceAll(" ", "␣")
    .replaceAll("\n", "↵");
const bytes = (s) => new TextEncoder().encode(s).length;
const charFromByte = (s, offset) => {
  let ix = 0,
    size = 0;
  for (const c of s) {
    if (size >= offset) break;
    size += bytes(c);
    ix += c.length;
  }
  return ix;
};
const state = {
  loaded: false,
  busy: false,
  model: { layers: 24, width: 896, concepts: [] },
  view: {
    runs: [null, null],
    layer: 14,
    focus: 0,
    lens: [[], []],
    a: [],
    b: [],
  },
  tokens: [],
  tokenPrompt: "",
  formatted: false,
  muted: [],
  boost: 1,
  boostRange: null,
  concept: "Поэтичность",
  mix: {},
  custom: [],
  auto: false,
  mode: "trajectory",
  tab: "console",
  catalog: { items: {} },
  treeOpen: true,
  layerOpen: 14,
  stream: "",
  livePending: false,
  breakpoints: [[14, "output", ""]],
  paused: null,
  attention: null,
  diagnostics: [],
  dock: "output",
  sampling: {
    temperature: 0,
    top_k: 40,
    top_p: 1,
    seed: 0,
    repetition_penalty: 1,
  },
};
let liveTimer = 0,
  draftTimer = 0;
let startupActive = true,
  startupModelOpened = false;
let startupPage = "projects";
function startupPageTitle() {
  return startupPage === "projects"
    ? "Projects"
    : startupPage === "new"
      ? "Choose a model for your project"
      : "Open a model";
}
function setStartupPage(page) {
  startupPage = page;
  const home = page === "projects";
  $("startup-project-actions").hidden = !home;
  document.querySelector(".startup-projects").hidden = !home;
  $("startup-recent").hidden =
    !home || !$("startup-recent-list").childElementCount;
  document.querySelector(".startup-sources").hidden = home;
  document.querySelector(".compute-device").hidden = home;
  $("startup-back").hidden = home;
  uiLabel($("startup-back"), page === "switch" ? "Close" : "Back to projects");
  uiLabel($("startup-title"), startupPageTitle());
}
$("startup-new-project").onclick = () => {
  setStartupPage("new");
  $("startup-browse").focus();
};
function openModelPicker() {
  startupActive = true;
  startupModelOpened = false;
  const picker = $("switch-model-dialog");
  if (state.loaded && !picker.open) {
    picker.append($("startup"));
    picker.showModal();
  }
  $("startup").hidden = false;
  setStartupPage(state.loaded ? "switch" : "new");
  for (const node of [
    $("workspace"),
    document.querySelector(".menubar"),
    document.querySelector(".debugbar"),
    $("generation-toolbar"),
    $("research-toolbar"),
  ])
    node.inert = true;
  selectStartup(null);
  refreshStartup({ busy: false, message: "Choose a model." });
  $("startup-browse").focus();
}
$("startup-back").onclick = () => {
  if (startupPage === "switch") {
    closeStartup();
    return;
  }
  send("clear_startup_project");
  selectStartupProject(null);
  selectStartup(null);
  setStartupPage("projects");
  $("startup-new-project").focus();
};
$("switch-model-dialog").addEventListener("cancel", (e) => {
  e.preventDefault();
  if (!$("startup-back").disabled) closeStartup();
});
function closeStartup() {
  startupActive = false;
  $("startup").hidden = true;
  const picker = $("switch-model-dialog");
  if (picker.open) {
    picker.close();
    picker.after($("startup"));
  }
  $("workspace").inert = false;
  document.querySelector(".menubar").inert = false;
  document.querySelector(".debugbar").inert = false;
  $("generation-toolbar").inert = false;
  $("research-toolbar").inert = false;
}
function refreshStartup(data) {
  if (!startupActive) return;
  const failed = !!data.error;
  if (startupModelOpened && data.loaded && !data.busy && !data.error) {
    closeStartup();
    if (startupPage === "new") showAdaptation();
    return;
  }
  $("startup").classList.toggle("startup-error", failed);
  $("startup").setAttribute("aria-busy", String(!!data.busy));
  uiLabel(
    $("startup-title"),
    data.busy ? "Preparing model" : startupPageTitle(),
  );
  $("startup-message").hidden = !data.busy && !failed;
  uiLabel($("startup-message"), data.message);
  $("startup-track").hidden = !data.busy;
  $("startup-browse").disabled = !!data.busy;
  $("startup-back").disabled = !!data.busy;
  for (const id of [
    "startup-download",
    "startup-repo",
    "startup-refresh",
    "startup-device",
    "startup-open-project",
    "startup-new-project",
    "startup-clear-project",
  ])
    $(id).disabled = !!data.busy;
  $("startup-device").disabled = !!data.busy || state.loaded;
  document
    .querySelectorAll(
      "#startup-project-library button, #startup-recent-list button",
    )
    .forEach((b) => (b.disabled = !!data.busy));
  document
    .querySelectorAll("[data-repo]")
    .forEach((b) => (b.disabled = !!data.busy));
  $("startup-library")
    .querySelectorAll("button")
    .forEach((b) => (b.disabled = !!data.busy));
}
function selectStartup(data) {
  $("startup-path").value = data?.path || "";
}
$("startup-browse").onclick = () => send("browse_startup_model");
$("startup-open-project").onclick = () => send("browse_startup_project");
$("startup-clear-project").onclick = () => send("clear_startup_project");
function renderStartupRecent(items) {
  const list = $("startup-recent-list");
  list.replaceChildren();
  for (const item of items.filter(
    (item) => item.available && /\.aml$/i.test(item.path),
  )) {
    const entry = button("", () =>
      send("select_startup_project", { path: item.path }),
    );
    const path = displayDatasetPath(item.path);
    const folder = path.slice(
      0,
      Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\")) + 1,
    );
    const label = elem("span", null, "recent-file");
    label.append(elem("strong", item.name), elem("small", folder));
    entry.append(label, uiEl("span", "Open", "recent-open"));
    entry.title = path;
    entry.disabled = !!state.busy;
    list.append(entry);
  }
  $("startup-recent").hidden =
    startupPage !== "projects" || !list.childElementCount;
}
function renderStartupProjects(items) {
  pythonFlow.examples = items;
  const root = $("startup-project-library");
  root.replaceChildren();
  for (const item of items) {
    const b = button("", () =>
      send("select_startup_project", { path: item.path }),
    );
    b.title = item.path;
    b.append(
      icon(item.kind === "home" ? "house" : "manual"),
      uiEl("strong", item.name),
      uiEl("span", item.description),
    );
    root.append(b);
  }
}
function selectStartupProject(data) {
  if (data && startupActive && startupPage === "projects")
    setStartupPage("existing");
  $("startup-project-selection").hidden = !data;
  $("startup-project-path").textContent = data
    ? data.path.replace(/^\\\\\?\\/, "")
    : "";
}
$("startup-refresh").onclick = () => send("refresh_local_models");
$("startup-device").onchange = () =>
  send("select_device", { device: $("startup-device").value });
function renderLocalModels(items) {
  $("library-count").textContent = items.length;
  const root = $("startup-library");
  root.replaceChildren();
  for (const item of items) {
    const b = button(
      "",
      () => send("select_local_model", { path: item.path }),
      "local-model",
    );
    b.title = item.path;
    b.append(
      icon("cube"),
      elem("strong", item.name),
      elem(
        "span",
        item.architecture +
          " · " +
          (item.bytes / 1024 / 1024).toFixed(1) +
          " MiB",
      ),
    );
    root.append(b);
  }
  if (!items.length)
    root.append(
      uiEl(
        "p",
        "No models found in the application models folder. Use Browse to open another folder.",
        "startup-note",
      ),
    );
}
document.querySelectorAll("[data-repo]").forEach(
  (b) =>
    (b.onclick = () => {
      $("startup-repo").value = b.dataset.repo;
      $("startup-repo").focus();
    }),
);
$("startup-download").onclick = () => {
  const repo = $("startup-repo").value.trim();
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(repo)) {
    refreshStartup({
      loaded: false,
      busy: false,
      error: true,
      message: "Enter a model ID in the form organization/model-name.",
    });
    return;
  }
  selectStartup(null);
  refreshStartup({
    loaded: false,
    busy: true,
    message: "Connecting to Hugging Face…",
  });
  send("download_model", { repo });
};
$("workspace").inert = true;
document.querySelector(".menubar").inert = true;
document.querySelector(".debugbar").inert = true;
$("generation-toolbar").inert = true;
$("research-toolbar").inert = true;
const samplingInputs = [...document.querySelectorAll("[data-sampling]")];
function refreshStatus(data) {
  refreshStartup(data);
  state.loaded = data.loaded;
  state.busy = data.busy;
  const node = $("status");
  node.className = data.error ? "error" : data.busy ? "busy" : "";
  node.replaceChildren(elem("i"), uiEl("span", data.message));
  node.title = data.message;
  document
    .querySelectorAll("[data-ready]")
    .forEach((b) => (b.disabled = !data.loaded || data.busy));
  $("top-runtime").replaceChildren(
    elem("i"),
    uiEl(
      "span",
      data.busy
        ? "Running…"
        : data.error
          ? "Error"
          : data.loaded
            ? "Ready"
            : "No model",
    ),
  );
  $("top-runtime").title = data.message || "";
  if (data.error) {
    state.diagnostics.unshift({
      message: data.message,
      time: new Date().toLocaleTimeString(),
    });
    state.diagnostics = state.diagnostics.slice(0, 100);
    renderProblems();
  }
  if (!state.busy) state.paused = null;
  if (!state.busy) renderDebugger();
  updateDebugbar();
  renderAttentionSelection();
  if ($("research-panel").childElementCount) renderResearchPanel();
  $("attention-load").disabled = state.busy || !!tokenReason();
  $("calculate-lens").disabled = data.busy || !data.loaded;
  if (state.research === false) {
    for (const id of [
      "run-b",
      "example",
      "attention-load",
      "calculate-lens",
      "debug-pause",
      "debug-restart",
      "debug-layer",
      "debug-into",
      "debug-token",
    ])
      $(id).disabled = true;
  }
  if (!state.busy && state.livePending) {
    state.livePending = false;
    queueLive();
  }
}
function settings(inspect) {
  return {
    layer: Number($("target-layer").value || 0),
    strength: Number($("strength").value),
    concept: state.concept,
    mix: state.mix,
    muted: state.muted,
    boost: state.boost,
    boost_bytes: state.boostRange,
    max_tokens: Number($("max-tokens").value),
    inspect_prompt: inspect,
    sampling: { ...state.sampling },
  };
}
function configure(s) {
  $("target-layer").value = String(s.layer);
  const limit = $("max-tokens");
  limit.querySelector("[data-recorded]")?.remove();
  const limitValue = String(s.max_tokens);
  if (![...limit.options].some((option) => option.value === limitValue)) {
    const option = elem("option", limitValue);
    option.dataset.recorded = "true";
    limit.add(option);
  }
  limit.value = limitValue;
  $("strength").value = String(s.strength);
  $("strength-value").textContent = signed(s.strength);
  state.concept = s.concept;
  state.mix = { ...s.mix };
  state.muted = [...s.muted];
  state.boost = s.boost;
  state.boostRange = s.boost_bytes;
  if (s.sampling) {
    state.sampling = { ...s.sampling };
    for (const input of samplingInputs)
      input.value = state.sampling[input.dataset.sampling];
  }
  renderTokens();
  renderKnockout();
}
function run(slot, inspect, debug = false) {
  if (!state.loaded || state.busy || !prompt.value.trim()) return;
  send("run", {
    slot,
    prompt: prompt.value,
    settings: settings(inspect),
    debug,
  });
}
function queueLive() {
  clearTimeout(liveTimer);
  if (!state.auto || state.research === false) return;
  liveTimer = setTimeout(() => {
    if (state.busy) {
      state.livePending = true;
      return;
    }
    run(1, true);
  }, 300);
}
function setVisualization(mode) {
  state.visualization = mode === "attention" ? "attention" : "activations";
  uiLabel(
    $("visualization-note"),
    state.visualization === "attention"
      ? "Attention shows how the selected token weights earlier tokens. It is not a full explanation of the answer."
      : "Activations show the selected token’s internal representation across model layers.",
  );
  $("activation-view").hidden = state.visualization !== "activations";
  $("attention").hidden = state.visualization !== "attention";
  document.querySelector(".chart-tools").hidden =
    state.visualization !== "activations";
  for (const name of ["activations", "attention"]) {
    const b = $("show-" + name);
    b.setAttribute("aria-selected", String(state.visualization === name));
  }
  setPanel("activation-content", true);
  renderAttentionSelection();
  if (mode === "attention") renderAttention();
  else requestAnimationFrame(updatePlot);
}
function pickTab(tab) {
  if (tab === "attention") {
    setVisualization("attention");
    tab = "console";
  }
  if (tab === "prompt") tab = "console";
  state.tab = tab;
  window.workspaceGuide?.refresh();
  window.adapterExplorer?.onTab(tab);
  for (const name of ["console", "tensors", "compare", "adapter-view"]) {
    $(name).hidden = name !== tab;
  }
  document.body.classList.remove("prompt-mode");
  document.querySelectorAll("[data-tab]").forEach((b) => {
    b.classList.toggle("selected", b.dataset.tab === tab);
    b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  });
  if (tab === "tensors") renderTensors();
  if (tab === "compare") renderComparison();
}

function renderTree() {
  if (window.adapterExplorer?.renderTree()) return;
  const target = $("tree");
  target.replaceChildren();
  const row = (
    text,
    depth,
    glyph,
    action,
    { cls = "", arrow = "", layer } = {},
  ) => {
    const b = button("", action, "tree-row depth-" + depth + " " + cls);
    if (arrow) b.append(elem("span", arrow, "chevron"));
    if (layer !== undefined) {
      b.oncontextmenu = (e) => {
        e.preventDefault();
        layerMenu(b, layer);
      };
      const points = state.breakpoints.filter((x) => x[0] === layer);
      if (points.length) {
        const mark = elem("i", points.some((p) => p[2]) ? "◉" : "●", "bp");
        mark.title = points
          .map((p) => p[1] + (p[2] ? " · " + p[2] : ""))
          .join("\n");
        b.append(mark);
      }
    }
    b.append(
      icon(glyph, glyph === "folder" ? "folder" : ""),
      uiEl("span", text),
    );
    target.append(b);
  };
  if (
    window.adapterExplorer &&
    !document.querySelector('[data-tab="adapter-view"]').hidden
  ) {
    const b = button("Compare in Explorer", () =>
      window.adapterExplorer.open(),
    );
    target.append(b);
  }
  const filter = (query) => {
    state.adapterTensor = null;
    $("tensor-filter").value = query;
    pickTab("tensors");
  };
  row(
    state.model.name || "Qwen2.5-0.5B-Instruct",
    0,
    "cube",
    () => filter(""),
    { cls: "root" },
  );
  if (state.research === false) {
    const groups = new Set(
      Object.keys(state.catalog.items).map((key) => key.split(/[./]/, 1)[0]),
    );
    for (const group of groups) row(group, 1, "folder", () => filter(group));
    return;
  }
  row("Embeddings", 1, "folder", () => filter("embed_tokens"), { arrow: "›" });
  row(
    "Decoder layers",
    1,
    "folder",
    () => {
      state.treeOpen = !state.treeOpen;
      renderTree();
    },
    { arrow: state.treeOpen ? "⌄" : "›" },
  );
  if (state.treeOpen) {
    const l = state.view.layer;
    const visible = new Set([
      0,
      ...[l - 1, l, l + 1].filter((i) => i > 0 && i < state.model.layers),
      state.model.layers - 1,
    ]);
    let expanded = false;
    for (let i = 0; i < state.model.layers; i++) {
      if (!visible.has(i) && !expanded) {
        expanded = true;
        const show = button(
          "···",
          () => {
            state.allLayers = !state.allLayers;
            renderTree();
          },
          "quiet tree-row depth-2",
        );
        show.title = "Показать все слои";
        target.append(show);
      }
      if (!visible.has(i) && !state.allLayers) continue;
      row(
        "Layer " + String(i).padStart(2, "0"),
        2,
        "file",
        () => {
          state.layerOpen = state.layerOpen === i ? null : i;
          send("layer", { index: i });
          renderTree();
        },
        {
          cls: l === i ? "on" : "",
          arrow: state.layerOpen === i ? "⌄" : "›",
          layer: i,
        },
      );
      if (i === state.layerOpen) {
        for (const [name, desc] of [
          ["Input norm", "input_layernorm"],
          ["Self attention", "self_attn"],
          ["MLP", "mlp"],
          ["Residual output", null],
        ]) {
          row(name, 3, "cube", () =>
            desc ? filter("layers." + i + "." + desc) : revealInspector(),
          );
        }
      }
    }
  }
  const project = state.adapterProject,
    kind = project?.workflows?.active || "documents";
  const adapter =
    kind === "documents"
      ? project?.adapter
      : project?.workflows?.tasks?.[kind]?.adapter;
  if (adapter) {
    row(
      "LoRA · " +
        uiT(
          {
            documents: "Document Chat",
            tools: "Tool Calling",
            structured: "Structured Output",
            behavior: "Response Behavior",
          }[kind],
        ),
      1,
      "folder",
      () => {
        state.loraOpen = state.loraOpen === false;
        renderTree();
      },
      { arrow: state.loraOpen === false ? "›" : "⌄" },
    );
    if (state.loraOpen !== false) {
      const matrices = adapter.matrices || [
        ["a", "lm_head.lora_A"],
        ["b", "lm_head.lora_B"],
      ];
      const groups = new Map();
      for (const entry of matrices) {
        const match = entry[1].match(/^model\.layers\.(\d+)\./);
        if (!match) {
          row(entry[1], 2, "cube", () =>
            inspectAdapterMatrix(kind, entry[0], 0),
          );
          continue;
        }
        if (!groups.has(match[1])) groups.set(match[1], []);
        groups.get(match[1]).push(entry);
      }
      state.loraLayers ??= new Set();
      for (const [layer, entries] of [...groups].sort(
        (a, b) => Number(a[0]) - Number(b[0]),
      )) {
        const open = state.loraLayers.has(layer);
        row(
          uiT("Layer") + " " + layer,
          2,
          "folder",
          () => {
            open ? state.loraLayers.delete(layer) : state.loraLayers.add(layer);
            renderTree();
          },
          { arrow: open ? "⌄" : "›" },
        );
        if (open)
          for (const [key, label] of entries)
            row(label.replace(/^model\.layers\.\d+\./, ""), 3, "cube", () =>
              inspectAdapterMatrix(kind, key, 0),
            );
      }
    }
  }
  row("Final norm", 1, "folder", () => filter("model.norm"), { arrow: "›" });
  row(
    "Output head",
    1,
    "folder",
    () =>
      filter(
        "lm_head model.embed_tokens".split(" ")[
          Number(!Object.keys(state.catalog.items).includes("lm_head.weight"))
        ],
      ),
    { arrow: "›" },
  );
}
function renderRuns() {
  const runs = state.view.runs,
    view = $("runs"),
    first = runs[0],
    second = runs[1];
  view.replaceChildren();
  for (let slot = 0; slot < 2; slot++) {
    const run = runs[slot],
      text = runLabel(slot, run);
    const action = button(
      "",
      () => send("focus_run", { slot }),
      "run-row" + (state.view.focus === slot && run ? " on" : ""),
    );
    action.title = text;
    action.append(
      elem("i", null, "dot " + (slot === 0 ? "a" : "b")),
      uiEl("span", text),
    );
    action.disabled = !run;
    view.append(action);
  }
  const depths = new Map();
  for (const branch of state.view.branches || []) {
    const depth =
      branch.parent == null ? 0 : (depths.get(branch.parent) ?? 0) + 1;
    depths.set(branch.id, depth);
    const item = commandButton(branch.name, () =>
      send("checkout", { id: branch.id }),
    );
    item.classList.add("run-row", "branch-row");
    item.style.paddingLeft = 15 + Math.min(depth, 5) * 11 + "px";
    item.title = branch.steps + " токенов · открыть в B";
    item.classList.toggle("on", state.view.branch_origin?.[1] === branch.id);
    item.querySelector(".menu-icon").replaceChildren(icon("split"));
    view.append(item);
  }
  $("legend-b").lastChild.textContent = uiT(runLabel(1, second));
}
function renderTokens() {
  syncBoostActions();
  const area = $("input-tokens");
  area.replaceChildren();
  if (state.tokenPrompt !== prompt.value) {
    area.append(
      uiEl(
        "span",
        "Нажмите «Токенизировать», чтобы разобрать изменения.",
        "muted",
      ),
    );
    return;
  }
  const cur = state.view.current;
  for (const [index, t] of state.tokens.entries()) {
    const chip = elem("div", null, "token-chip");
    const selected =
      cur?.kind === "input" &&
      cur.prompt === prompt.value &&
      (state.formatted
        ? cur.index === index
        : cur.user_index === index && cur.user_byte);
    const boosted =
      !state.formatted &&
      state.boostRange &&
      t.start < state.boostRange[1] &&
      t.end > state.boostRange[0];
    const b = rawButton(
      t.piece.replace(/^␣/, "") || t.piece,
      () => {
        if (!state.formatted) {
          prompt.focus({ preventScroll: true });
          prompt.setSelectionRange(
            charFromByte(prompt.value, t.start),
            charFromByte(prompt.value, t.end),
          );
          syncBoostActions();
        }
        send("select_input", {
          prompt: prompt.value,
          formatted: state.formatted,
          index,
          start: t.start,
          end: t.end,
        });
      },
      selected ? "on" : boosted ? "boosted" : "",
    );
    b.title = "ID " + t.id + " · байты " + t.start + "–" + t.end;
    chip.append(b, elem("small", index));
    area.append(chip);
  }
  if (!state.tokens.length)
    area.append(
      uiEl("span", "Введите промпт и нажмите «Токенизировать».", "muted"),
    );
}
function renderResults() {
  const panel = $("results");
  panel.replaceChildren();
  const [a, b] = state.view.runs,
    diff = state.view.difference;
  const pair = a && b && state.research !== false;
  const jump = $("find-difference");
  jump.hidden = !(pair && state.view.same_input && Number.isInteger(diff));
  const summary = $("output-comparison");
  summary.textContent = !pair
    ? ""
    : !state.view.same_input
      ? uiT("Different input tokens")
      : Number.isInteger(diff)
        ? uiT("First differing token") + " · " + (diff + 1)
        : uiT("Identical output tokens") + " · " + a.steps.length;
  if (state.research === false) {
    const card = elem("article", null, "run-result");
    card.style.gridColumn = "1 / -1";
    card.append(uiEl("h3", "A · Base model · Transformers"));
    const answer = elem(
      "p",
      state.externalOutput?.text || "Run Base to generate text.",
    );
    answer.style.whiteSpace = "pre-wrap";
    answer.style.padding = "12px";
    card.append(answer);
    card.append(
      elem(
        "small",
        state.externalOutput
          ? state.externalOutput.tokens +
              " tokens · " +
              state.externalOutput.elapsed_ms +
              " ms"
          : "Research traces are unavailable for this architecture.",
      ),
    );
    panel.append(card);
    return;
  }
  state.view.runs.forEach((run, slot) => {
    const card = elem("article", null, "run-result");
    card.append(uiEl("h3", runLabel(slot, run)));
    const answer = elem("div", null, "answer"),
      cur = state.view.current;
    if (run) {
      if (run.text) card.append(elem("p", run.text, "output-text"));
      for (const [index, step] of run.steps.entries()) {
        const active =
          state.view.focus === slot &&
          cur?.kind === "decode" &&
          cur.index === index;
        const first = !jump.hidden && index === diff;
        const b = rawButton(
          pieces(step.piece),
          () => send("choose", { slot, position: { kind: "decode", index } }),
          [
            active ? "on" : "",
            first ? "first" : "",
            step.entropy > 3 ? "uncertain" : "",
          ].join(" "),
        );
        b.title =
          step.piece +
          " · ID " +
          step.id +
          " · энтропия " +
          fixed(step.entropy, 3) +
          " нат";
        answer.append(b);
      }
      if (!run.steps.length) answer.append(elem("span", run.stop, "muted"));
      answer.title = run.text;
    } else {
      answer.append(uiEl("span", "Нет прогона", "muted"));
    }
    card.append(answer);
    panel.append(card);
  });
  if (state.stream) {
    const live = elem("p", state.stream, "muted");
    live.style.gridColumn = "1 / -1";
    panel.append(live);
  }
}
function renderInspector() {
  const v = state.view,
    c = v.current;
  $("selected-layer").textContent = uiT("Layer") + " " + v.layer;
  $("previous-layer").disabled = !state.loaded || state.busy || v.layer <= 0;
  $("next-layer").disabled =
    !state.loaded || state.busy || v.layer + 1 >= state.model.layers;
  $("token-tile").textContent = c ? pieces(c.token.piece) : "—";
  uiLabel(
    $("token-position"),
    c
      ? c.kind === "input"
        ? "Позиция " + (c.user_byte ? c.user_index : c.index) + " · Вход"
        : "Шаг " + (c.index + 1) + " · Ответ"
      : "Выберите токен",
  );
  $("token-id").textContent = c
    ? "ID " +
      c.token.id +
      (c.kind === "decode" ? " · отрыв top‑1 " + fixed(c.margin, 3) : "")
    : "";
  $("candidates").hidden = c?.kind !== "decode";
  const list = $("candidate-list");
  list.replaceChildren();
  if (c?.choices) {
    list.append(elem("small", "Энтропия " + fixed(c.entropy, 3) + " нат"));
    if (Number.isFinite(c.sampling_probability))
      list.append(
        elem(
          "small",
          "Вероятность выбранного токена после фильтров: " +
            fixed(c.sampling_probability * 100, 2) +
            "%",
        ),
      );
    for (const choice of c.choices.slice(0, 3)) {
      const p = elem("progress");
      p.max = 1;
      p.value = choice.probability;
      const item = elem("div", null, "candidate");
      item.title = "ID " + choice.id + " · логит " + fixed(choice.logit, 3);
      item.append(
        elem("code", pieces(choice.piece)),
        p,
        elem("span", fixed(choice.probability * 100, 1) + "%"),
      );
      list.append(item);
    }
  }
  const lens = $("lens");
  lens.replaceChildren();
  if (v.lens.some((x) => x.length)) {
    const table = elem("table"),
      head = table.createTHead().insertRow();
    for (const name of ["Слой", "A", "B"]) {
      head.append(uiEl("th", name));
    }
    const body = table.createTBody();
    for (let i = 0; i < state.model.layers; i++) {
      const row = body.insertRow();
      row.dataset.layer = i;
      row.classList.toggle("selected", i === v.layer);
      row.onclick = () => send("layer", { index: i });
      row.insertCell().textContent = String(i).padStart(2, "0");
      for (const rows of v.lens) {
        const result = rows[i],
          cell = row.insertCell();
        cell.textContent = result ? pieces(result.top.piece) : "—";
        if (result)
          cell.title =
            "ID " +
            result.top.id +
            " · логит " +
            fixed(result.top.logit, 3) +
            (result.candidates.length
              ? "\n" +
                result.candidates
                  .map((c) => pieces(c.piece) + ": " + fixed(c.logit, 3))
                  .join("\n")
              : "");
      }
    }
    lens.append(table);
    const selected = body.querySelector("tr.selected");
    if (selected)
      lens.scrollTop = Math.max(0, selected.offsetTop - table.offsetTop - 57);
  } else {
    lens.append(
      uiEl(
        "small",
        v.can_lens
          ? "Проекция по слоям для выбранной позиции"
          : "Выберите токен после прогона",
        "muted",
      ),
    );
  }
  $("calculate-lens").hidden = !v.can_lens || v.lens.some((x) => x.length);
  uiLabel($("diff-layer"), "Слой " + v.layer + " · A vs B");
  $("cosine").textContent = v.metrics ? fixed(v.metrics[0], 4) : "—";
  $("l2").textContent = v.metrics ? fixed(v.metrics[1], 4) : "—";
  uiLabel(
    $("diff-note"),
    v.metrics && !v.same_prefix ? "У A и B различаются входные контексты." : "",
  );
}
function renderKnockout() {
  const box = $("knockout");
  box.hidden = !state.muted.length;
  box.textContent = state.muted.length
    ? "Knockout · " + state.muted.length + " координат"
    : "";
}
function renderComparison() {
  const v = state.view,
    a = v.runs[0],
    b = v.runs[1],
    table = $("compare-list");
  table.replaceChildren();
  $("compare-find").disabled = !a || !b;
  if (!a || !b) {
    uiLabel($("compare-status"), "Запустите Base и Edited для сравнения.");
    return;
  }
  $("compare-status").textContent =
    (v.same_input
      ? "Входные токены совпадают."
      : "Входные токены различаются.") +
    (v.difference == null
      ? " Выходные токены совпадают."
      : " Первое расхождение на шаге " + (v.difference + 1) + ".");
  for (let i = 0; i < Math.max(a.steps.length, b.steps.length); i++) {
    const aa = a.steps[i],
      bb = b.steps[i],
      row = table.insertRow();
    row.dataset.step = i;
    row.className = i === v.difference ? "diff-step" : "";
    row.onclick = () => {
      send("choose", {
        slot: Number(!aa),
        position: { kind: "decode", index: i },
      });
    };
    for (const value of [
      i + 1,
      aa ? pieces(aa.piece) + " · " + aa.id : "—",
      bb ? pieces(bb.piece) + " · " + bb.id : "—",
      fixed(aa?.margin, 3),
      fixed(bb?.margin, 3),
    ])
      row.insertCell().textContent = value;
  }
}
function renderTensors() {
  if (state.adapterTensor) {
    renderAdapterMatrix(state.adapterTensor);
    return;
  }
  uiLabel($("weights-path"), state.catalog.file || "Откройте файл весов.");
  const list = $("tensor-list"),
    query = $("tensor-filter").value.trim().toLowerCase();
  list.replaceChildren();
  for (const [key, value] of Object.entries(state.catalog.items)) {
    if (!key.toLowerCase().includes(query)) continue;
    const row = list.insertRow();
    row.dataset.tensor = key;
    row.onclick = () => send("read_tensor", { key });
    for (const valueText of [key, value.dtype, value.shape.join(" × ")])
      row.insertCell().textContent = valueText;
  }
}
function renderSample({ key, data }) {
  const area = $("tensor-sample");
  area.replaceChildren(elem("h2", key));
  const values = data.filter((v) => Number.isFinite(v));
  if (!values.length) {
    area.append(uiEl("p", "В выборке нет конечных значений"));
    return;
  }
  const min = Math.min(...values),
    max = Math.max(...values),
    bins = Array(32).fill(0);
  values.forEach(
    (v) =>
      bins[
        Math.min(31, Math.floor((32 * (v - min)) / Math.max(max - min, 1e-8)))
      ]++,
  );
  const hist = elem("div", null, "histogram");
  bins.forEach((n, i) => {
    const bar = elem("div");
    bar.style.height = (n / Math.max(...bins)) * 100 + "%";
    bar.title = "Интервал " + (i + 1) + " · " + n;
    hist.append(bar);
  });
  area.append(
    elem(
      "p",
      "Первые " +
        data.length +
        " значений · min " +
        fixed(min, 5) +
        " · max " +
        fixed(max, 5),
    ),
    hist,
    elem(
      "pre",
      data
        .slice(0, 48)
        .map((v) => fixed(v, 5))
        .join("  "),
      "tensor-preview",
    ),
  );
}
const plot = createPlot(
  $("plot"),
  $("plot-tooltip"),
  (index) => send("layer", { index }),
  (index) => {
    const layer = state.view.layer;
    if (Number($("target-layer").value) !== layer) {
      $("target-layer").value = String(layer);
      state.muted = [];
    }
    state.muted = state.muted.includes(index)
      ? state.muted.filter((x) => x !== index)
      : [...state.muted, index];
    renderKnockout();
    updatePlot();
    queueLive();
  },
);
function updatePlot() {
  const coordinates = state.mode !== "trajectory";
  $("legend-a").lastChild.textContent = uiT(
    coordinates ? "Non-negative coordinate" : runNames[0],
  );
  $("legend-b").lastChild.textContent = coordinates
    ? uiT("Negative coordinate")
    : runLabel(1, state.view.runs[1]);
  const mode = $("comparison-mode").selectedIndex;
  plot.update({
    a: mode === 2 ? [] : state.view.a,
    b: mode === 1 ? [] : state.view.b,
    layer: state.view.layer,
    values: state.view.layer_values || [],
    muted:
      Number($("target-layer").value) === state.view.layer ? state.muted : [],
    mode: state.mode,
    projection: $("projection").value,
  });
}
function showModal(title, content) {
  const dialog = $("modal");
  uiLabel($("modal-title"), title);
  $("modal-body").replaceChildren(...content);
  if (!dialog.open) dialog.showModal();
}
const closeModal = () => $("modal").close();
function actionButton(label, action) {
  return button(label, () => {
    closeModal();
    send(action, action === "save_runs" ? { prompt: prompt.value } : {});
  });
}
function focusGeneration() {
  $("generation-settings-box").open = true;
  showResearch();
  renderResearchPanel();
  revealInspector();
  $("sampling-temperature").focus();
}
function syncBoostActions() {
  $("boost-selection").disabled = prompt.selectionStart === prompt.selectionEnd;
  $("clear-boost").disabled = !state.boostRange;
}
function availableConcepts() {
  return [
    ...state.model.concepts,
    ...state.custom
      .filter((c) => c.layer === Number($("target-layer").value))
      .map((c) => c.name),
  ];
}
function options() {
  $("target-layer").closest("details").open = true;
  const list = availableConcepts(),
    field = uiEl("label", "Основной концепт"),
    choice = elem("select");
  for (const name of list) {
    const option = elem("option", name);
    option.value = name;
    choice.add(option);
  }
  choice.value = list.includes(state.concept) ? state.concept : list[0];
  choice.onchange = () => {
    state.concept = choice.value;
    queueLive();
  };
  field.append(choice);
  const attention = elem("input");
  attention.type = "range";
  attention.min = 1;
  attention.max = 5;
  attention.step = 0.1;
  attention.value = state.boost;
  const boostValue = elem("output", fixed(state.boost, 1) + "×");
  attention.oninput = () => {
    state.boost = Number(attention.value);
    boostValue.textContent = fixed(state.boost, 1) + "×";
    queueLive();
  };
  const boost = uiEl("label", "Усиление внимания");
  boost.append(attention, boostValue);
  const auto = elem("input");
  auto.type = "checkbox";
  auto.checked = state.auto;
  auto.onchange = () => {
    state.auto = auto.checked;
    if (state.auto) queueLive();
  };
  const autoLabel = elem("label", null, "check");
  autoLabel.append(auto, uiEl("span", "Live Auto‑Run · 300 мс"));
  const mix = elem("details");
  const head = uiEl("summary", "Смесь концептов");
  mix.append(head);
  for (const name of list.filter((n) => n !== choice.value)) {
    const row = elem("div", null, "mix"),
      slider = elem("input"),
      value = elem("output", signed(state.mix[name] || 0));
    slider.type = "range";
    slider.min = -5;
    slider.max = 5;
    slider.step = 0.5;
    slider.value = state.mix[name] || 0;
    slider.setAttribute("aria-label", name);
    slider.oninput = () => {
      state.mix[name] = Number(slider.value);
      value.textContent = signed(state.mix[name]);
      queueLive();
    };
    row.append(elem("span", name), slider, value);
    mix.append(row);
  }
  const add = button("+ Создать концепт", () => conceptDialog(false));
  const fix = button("Quick Fix", () => conceptDialog(true));
  fix.disabled = !state.view.runs[state.view.focus];
  const scan = button("Скан концептов", () =>
    send("scan", {
      text: prompt.value,
      layer: Number($("target-layer").value),
    }),
  );
  const reset = button("Сбросить вмешательства", () => {
    state.mix = {};
    state.boost = 1;
    state.boostRange = null;
    state.muted = [];
    $("strength").value = "0";
    $("strength-value").textContent = "+0.0";
    renderTokens();
    renderKnockout();
    updatePlot();
    queueLive();
    options();
  });
  revealInspector();
  const host = $("intervention-options");
  host.replaceChildren(
    uiEl(
      "p",
      "Choose a concept to steer the selected layer. Strength 0 disables steering; token boost is configured separately.",
      "muted",
    ),
    field,
    boost,
    autoLabel,
    mix,
    add,
    fix,
    scan,
    reset,
  );
  host.closest("details").open = true;
  host.scrollIntoView?.({ block: "nearest" });
}
function conceptDialog(quick) {
  const name = elem("input");
  name.type = "text";
  name.maxLength = 48;
  const pos = elem("textarea"),
    neg = elem("textarea");
  pos.rows = 3;
  neg.rows = 3;
  const fields = [];
  const attach = (title, node) => {
    const l = elem("label", title);
    l.append(node);
    fields.push(l);
  };
  if (quick) {
    const run = state.view.runs[state.view.focus];
    if (!run) return;
    let n = 1;
    while (state.custom.some((c) => c.name === "Fix #" + n)) n++;
    name.value = "Fix #" + n;
    const original = elem("p", run.text, "muted");
    attach("Исходный ответ", original);
    attach("Исправленный ответ", pos);
  } else {
    attach("Имя", name);
    attach("Положительные примеры · один на строку", pos);
    attach("Отрицательные примеры · один на строку", neg);
  }
  const l = () => Number($("target-layer").value);
  fields.push(
    button(
      quick ? "Применить и повторить B" : "Создать",
      () => {
        if (
          !name.value.trim() ||
          !pos.value.trim() ||
          (!quick && !neg.value.trim())
        )
          return;
        if (quick)
          send("fix", {
            name: name.value.trim(),
            layer: l(),
            good: pos.value,
            settings: settings(true),
          });
        else {
          const lines = (s) =>
            s
              .split("\n")
              .map((x) => x.trim())
              .filter(Boolean);
          send("fit", {
            name: name.value.trim(),
            layer: l(),
            plus: lines(pos.value),
            minus: lines(neg.value),
          });
        }
        closeModal();
      },
      "primary",
    ),
  );
  showModal(quick ? "Quick Fix" : "Новый концепт", fields);
}
function setPrompt(value) {
  prompt.value = value;
  $("line-numbers").textContent = value
    .split("\n")
    .map((_, i) => i + 1)
    .join("\n");
  state.boostRange = null;
}
window.receive = ({ event, data }) => {
  window.adapterExplorer?.onEvent(event, data);
  window.workspaceGuide?.onEvent(event, data);
  if (event === "status")
    appendAppLog(data.error ? "ERROR" : "INFO", data.message);
  if (event === "model")
    appendAppLog(
      "MODEL",
      [data.name, data.backend].filter(Boolean).join(" · "),
    );
  if (event === "python_line") {
    let message = data;
    try {
      const entry = JSON.parse(data);
      message = entry.stage || (entry.preview ? "Dataset preview" : message);
      if (entry.total) message += " · " + entry.done + "/" + entry.total;
    } catch {}
    appendAppLog("PYTHON", message);
  }
  if (event.startsWith("python_")) {
    pythonEvent(event, data);
    return;
  }
  switch (event) {
    case "ui_language":
      uiSetLanguage(data);
      break;
    case "compute_devices":
      $("startup-device").replaceChildren(
        ...data.items.map((item) => {
          const option = elem("option", item.label);
          option.value = item.id;
          return option;
        }),
      );
      $("startup-device").value = data.selected;
      break;
    case "startup_projects":
      renderStartupProjects(data);
      break;
    case "startup_project":
      selectStartupProject(data);
      break;
    case "startup_library":
      renderLocalModels(data);
      break;
    case "runtime_capabilities":
      state.research = data.research;
      state.externalOutput = null;
      state.adapterTensor = null;
      $("tensor-filter").value = "";
      $("tensor-sample").replaceChildren();
      renderTree();
      $("runtime-note")?.remove();
      if (!data.research) {
        const note = elem(
          "div",
          "Transformers · text generation only. Layer traces, interventions and debugger are unavailable for this architecture.",
          "runtime-note",
        );
        note.id = "runtime-note";
        $("prompt-content").prepend(note);
        openDock("output");
      }
      renderResults();
      break;
    case "external_output":
      state.externalOutput = data;
      renderResults();
      openDock("output");
      break;
    case "startup_selection":
      selectStartup(data);
      break;
    case "status":
      refreshStatus(data);
      pythonEvent(event, data);
      window.knowledgeEvent?.(event, data);
      break;
    case "workspace_project":
      pythonFlow.projectActive = false;
      break;
    case "model_picker":
      openModelPicker();
      break;
    case "model":
      startupModelOpened = true;
      if (data.path) {
        if (pythonFlow.settings.model !== data.path) {
          pythonFlow.manual = null;
          pythonFlow.baseline = "";
          pythonFlow.trainDraft = null;
          pythonFlow.checkDrafts = {};
          pythonFlow.loadedCheck = null;
          pythonFlow.stage = "train";
          pythonFlow.goalChosen = false;
          pythonFlow.projectActive = false;
          pythonFlow.sample = null;
          pythonFlow.title = "";
          pythonFlow.settings.operation = "train";
          pythonFlow.settings.dataset = "";
          pythonFlow.settings.output = "";
        }
        pythonFlow.settings.model = data.path;
        pythonFlow.settings.task = "text";
        pythonFlow.settings.device =
          data.device || $("startup-device").value || "cpu";
        pythonFlow.source = "";
      }
      state.model = data;
      state.custom = [];
      state.layerOpen = data.target_layer;
      $("model-title").textContent = data.name;
      $("device").textContent = data.backend.startsWith("PyTorch")
        ? data.backend
        : "Candle · " + data.backend;
      uiLabel(
        $("dimensions"),
        data.name +
          " · " +
          data.layers +
          " слоя · " +
          data.width +
          " координат",
      );
      $("target-layer").replaceChildren();
      for (let i = 0; i < data.layers; i++) {
        const o = elem("option", i);
        o.value = i;
        $("target-layer").add(o);
      }
      $("target-layer").value = String(data.target_layer);
      renderTree();
      break;
    case "view": {
      const previous = state.view;
      state.view = data;
      if (
        data.layer !== previous.layer ||
        data.focus !== previous.focus ||
        JSON.stringify(data.current) !== JSON.stringify(previous.current)
      ) {
        state.attention = null;
        if (state.visualization === "attention") renderAttention();
      }
      updateDebugbar();
      $("attention-load").disabled = !!tokenReason();
      if (data.layer !== previous.layer) state.layerOpen = data.layer;
      renderRuns();
      renderResults();
      renderTree();
      renderInspector();
      renderComparison();
      renderTokens();
      updatePlot();
      $("variance").textContent = data.explained
        ? uiT("Explained variance") +
          " · " +
          data.explained.map((v) => fixed(v * 100, 1) + "%").join(" / ")
        : "";
      renderProfiler();
      renderAttentionSelection();
      const c = data.current;
      if (
        c?.kind === "input" &&
        c.prompt === prompt.value &&
        c.user_byte &&
        previous.current?.index !== c.index
      ) {
        prompt.focus({ preventScroll: true });
        prompt.setSelectionRange(
          ...c.user_byte.map((x) => charFromByte(prompt.value, x)),
        );
      }
      break;
    }
    case "tokens":
      state.tokens = data.items;
      state.tokenPrompt = data.prompt;
      state.formatted = data.formatted;
      $("chat-tokens").setAttribute("aria-pressed", String(state.formatted));
      renderTokens();
      break;
    case "prompt":
      setPrompt(data.text);
      renderTokens();
      break;
    case "settings":
      configure(data);
      break;
    case "catalog":
      state.catalog = data;
      renderTensors();
      renderTree();
      break;
    case "sample":
      renderSample(data);
      break;
    case "stream":
      state.stream = data.text;
      renderResults();
      break;
    case "tab":
      pickTab(data.name);
      break;
    case "concept":
      state.custom = state.custom.filter(
        (c) => c.name !== data.name || c.layer !== data.layer,
      );
      state.custom.push(data);
      state.concept = data.name;
      break;
    case "scan":
      showModal(
        "Сходство с концептами",
        data.map(([name, score]) =>
          elem("div", name + " · " + signed(score, 4)),
        ),
      );
      break;
    case "script_source":
      scriptDialog(data);
      break;
    case "script_preview":
      window.scriptPreview?.(data);
      break;
    case "script_report":
      renderScriptReport(data);
      break;
    case "layout":
      applyLayout(data);
      break;
    case "recent":
      state.recent = data;
      renderStartupRecent(data.items);
      break;
    case "notice":
      state.diagnostics.unshift({
        message: data.message,
        time: new Date().toLocaleTimeString(),
      });
      renderProblems();
      break;
    case "breakpoints":
      state.breakpoints = data;
      renderTree();
      break;
    case "paused":
      state.paused = data;
      state.busy = true;
      renderDebugger();
      updateDebugbar();
      $("top-runtime").classList.add("paused");
      $("top-runtime").replaceChildren(
        elem("i"),
        elem("span", "Paused at Layer " + data.location.layer),
      );
      break;
    case "debug_running":
      state.paused = null;
      updateDebugbar();
      renderDebugger();
      $("top-runtime").classList.remove("paused");
      break;
    case "debug_edit":
      if (state.paused) {
        state.paused.values[data.coordinate] = data.value;
        renderDebugger();
      }
      break;
    case "adapter_matrix":
      if (
        state.adapterRequest &&
        data.project === state.adapterRequest.project &&
        data.kind === state.adapterRequest.kind &&
        data.matrix === state.adapterRequest.matrix &&
        data.offset === state.adapterRequest.offset
      ) {
        state.adapterTensor = data;
        renderTensors();
      }
      break;
    case "attention":
      state.attention = data;
      renderAttention();
      break;
    default:
      window.knowledgeEvent?.(event, data);
  }
  if (event === "knowledge") {
    state.adapterProject = data;
    state.adapterRequest = null;
    if (state.adapterTensor) {
      state.adapterTensor = null;
      $("tensor-sample").replaceChildren();
      renderTensors();
    }
    renderTree();
  }
  window.toolEvent?.(event, data);
  window.workflowEvent?.(event, data);
};
document
  .querySelectorAll("[data-tab]")
  .forEach((b) => (b.onclick = () => pickTab(b.dataset.tab)));
document
  .querySelectorAll("[data-window]")
  .forEach(
    (b) => (b.onclick = () => send("window", { action: b.dataset.window })),
  );
$("dragbar").onmousedown = (e) => {
  if (e.button === 0 && !e.target.closest("button"))
    send("window", { action: "drag" });
};
$("dragbar").ondblclick = (e) => {
  if (!e.target.closest("button")) send("window", { action: "maximize" });
};
$("open-model").onclick = () => send("open_model");
$("open-weights").onclick = () => send("open_weights");
$("tokenize").onclick = () =>
  send("tokenize", { prompt: prompt.value, formatted: state.formatted });
$("chat-tokens").onclick = () => {
  state.formatted = !state.formatted;
  $("chat-tokens").setAttribute("aria-pressed", String(state.formatted));
  send("tokenize", { prompt: prompt.value, formatted: state.formatted });
};
$("boost-selection").onclick = () => {
  if (prompt.selectionStart === prompt.selectionEnd) return;
  state.boostRange = [
    bytes(prompt.value.slice(0, prompt.selectionStart)),
    bytes(prompt.value.slice(0, prompt.selectionEnd)),
  ];
  state.boost = Math.max(1.5, state.boost);
  renderTokens();
  queueLive();
};
prompt.addEventListener("selectionchange", syncBoostActions);
prompt.addEventListener("select", syncBoostActions);
$("max-tokens").onchange = queueLive;
for (const input of samplingInputs) {
  input.onchange = () => {
    const key = input.dataset.sampling;
    if (input.reportValidity() && input.value !== "") {
      state.sampling[key] = input.valueAsNumber;
      queueLive();
    } else input.value = state.sampling[key];
  };
}
$("run-a").onclick = () =>
  state.paused ? send("debug", { command: "continue" }) : run(0, true);
$("run-b").onclick = () => run(1, true);
$("cancel").onclick = () => send("cancel");
$("example").onclick = () => send("example");
$("options").onclick = options;
$("calculate-lens").onclick = () => send("lens");
$("find-difference").onclick = $("compare-find").onclick = () =>
  send("first_difference");
$("runs-menu").onclick = () => {
  const selected = state.view.runs[state.view.focus];
  const replay = actionButton("Воспроизвести выбранный", "replay"),
    save = actionButton("Сохранить A/B", "save_runs"),
    exportButton = actionButton("Экспорт .safetensors", "export_vector");
  replay.disabled = !selected || !state.loaded || state.busy;
  save.disabled = !state.view.runs.some(Boolean);
  exportButton.disabled = !selected?.has_vector;
  const fork = commandButton("Fork Selected Run", forkDialog);
  fork.disabled = !selected || state.busy;
  showModal("Прогоны", [
    replay,
    fork,
    save,
    actionButton("Открыть трассу…", "open_runs"),
    exportButton,
  ]);
};
$("tensor-filter").oninput = () => {
  state.adapterTensor = null;
  renderTensors();
};
$("strength").oninput = () => {
  $("strength-value").textContent = signed(Number($("strength").value));
  queueLive();
};
$("target-layer").onchange = () => {
  state.muted = [];
  state.mix = {};
  if (!availableConcepts().includes(state.concept))
    state.concept = state.model.concepts[0];
  renderKnockout();
  updatePlot();
  queueLive();
};
$("clear-boost").onclick = () => {
  state.boostRange = null;
  renderTokens();
  queueLive();
};
$("projection").onchange = () => {
  const value = $("projection").value;
  state.mode = value === "layer" ? "layer" : "trajectory";
  if (value === "baseline" || value === "pca")
    send("projection", { baseline: value === "baseline" });
  updatePlot();
};
$("reset-camera").onclick = () => plot.reset();
$("zoom-in").onclick = () => plot.zoom(1.2);
$("zoom-out").onclick = () => plot.zoom(1 / 1.2);
document.querySelectorAll("[data-chart]").forEach(
  (b) =>
    (b.onclick = () => {
      state.mode = b.dataset.chart;
      document
        .querySelectorAll("[data-chart]")
        .forEach((x) => x.classList.toggle("on", x === b));
      updatePlot();
    }),
);
prompt.oninput = () => {
  $("line-numbers").textContent = prompt.value
    .split("\n")
    .map((_, i) => i + 1)
    .join("\n");
  state.boostRange = null;
  renderTokens();
  queueLive();
  clearTimeout(draftTimer);
  draftTimer = setTimeout(() => send("draft", { prompt: prompt.value }), 500);
};
prompt.onscroll = () => ($("line-numbers").scrollTop = prompt.scrollTop);
prompt.onkeydown = (e) => {
  if (e.ctrlKey && e.key === "Enter") {
    e.preventDefault();
    run(e.shiftKey ? 1 : 0, true);
  }
};
refreshStatus({
  loaded: false,
  busy: true,
  message: "Initializing interface…",
});
renderTree();
renderRuns();
renderResults();
renderInspector();
send("init");

function updateDebugbar() {
  $("run-a").disabled = !state.paused && (!state.loaded || state.busy);
  uiLabel(
    $("run-a").querySelector("span"),
    state.paused ? "Continue" : "Run Base",
  );
  $("debug-pause").disabled = !state.busy || !!state.paused || !state.loaded;
  $("cancel").disabled = !state.busy;
  $("debug-restart").disabled =
    !state.loaded || state.busy || !state.view.runs[state.view.focus];
  for (const id of ["debug-layer", "debug-into", "debug-token"])
    $(id).disabled = !state.paused;
}
function revealInspector() {
  if (workspace.classList.contains("knowledge-open")) workflowVisible(false);
  setInspector(true);
  persistLayout();
}
function toggleInspector() {
  if ($("inspector").hidden || workflow.open) revealInspector();
  else {
    setInspector(false);
    persistLayout();
  }
}
function openDock(tab) {
  state.dock = tab;
  setDock(true);
  document
    .querySelectorAll("[data-dock]")
    .forEach((b) => b.classList.toggle("on", b.dataset.dock === tab));
  document
    .querySelectorAll(".dock-content")
    .forEach((d) => (d.hidden = d.id !== tab));
  if (tab === "debugger") renderDebugger();
  persistLayout();
}
function appendAppLog(level, message) {
  if (typeof message !== "string" || !message.trim()) return;
  const lines = $("app-log-lines");
  const atEnd = lines.scrollTop + lines.clientHeight >= lines.scrollHeight - 2;
  const row = elem(
    "div",
    new Date().toLocaleTimeString() +
      "  " +
      level +
      "  " +
      message.slice(0, 2000),
  );
  if (level === "ERROR") row.className = "app-log-error";
  lines.append(row);
  if (lines.childElementCount > 300) lines.firstElementChild.remove();
  if (atEnd || $("debugger").hidden) lines.scrollTop = lines.scrollHeight;
}
function renderDebugger() {
  const target = $("debug-controls");
  target.replaceChildren();
  const tools = elem("div", null, "debug-edit");
  if (state.paused) {
    tools.append(
      commandButton("Step Out", () => send("debug", { command: "out" })),
      commandButton("Run to Selected Layer", () =>
        send("run_to_layer", { layer: state.view.layer }),
      ),
    );
  }
  if (state.paused) target.append(tools);
  if (!state.paused) {
    target.append(
      uiEl(
        "p",
        state.busy
          ? "Model is running. Pause at the next safe point."
          : "Run with a breakpoint to inspect a live decoder layer.",
        "muted",
      ),
    );
    return;
  }
  const { location: l, values, cause, emitted } = state.paused;
  const left = elem("div"),
    right = elem("div"),
    grid = elem("div", null, "debug-grid");
  left.append(
    elem("strong", "Paused · " + cause),
    elem(
      "p",
      "Generation step " +
        (l.step + 1) +
        " · context position " +
        l.token_position,
    ),
    elem(
      "pre",
      "Generate Token " +
        (l.step + 1) +
        "\n  Forward Pass\n    Decoder Layer " +
        l.layer +
        "\n      " +
        l.stage,
    ),
  );
  if (emitted != null) left.append(elem("p", "Emitted token ID " + emitted));
  if (values.length) {
    const norm = Math.sqrt(values.reduce((acc, v) => acc + v * v, 0));
    const max = Math.max(...values),
      min = Math.min(...values);
    right.append(
      elem(
        "p",
        values.length +
          " values · L2 " +
          fixed(norm, 4) +
          " · min " +
          fixed(min, 4) +
          " · max " +
          fixed(max, 4),
      ),
      elem(
        "pre",
        "[0…15]  " +
          values
            .slice(0, 16)
            .map((v) => fixed(v, 3))
            .join("  "),
      ),
    );
  }
  if (l.stage === "output") {
    const input = elem("input"),
      value = elem("input"),
      editor = elem("div", null, "debug-edit");
    input.type = "number";
    input.min = 0;
    input.max = values.length - 1;
    input.value = 0;
    input.setAttribute("aria-label", "Coordinate");
    value.type = "number";
    value.step = "any";
    value.value = values[0];
    value.setAttribute("aria-label", "New activation value");
    input.oninput = () => (value.value = values[Number(input.value)] ?? "");
    editor.append(
      uiEl("span", "Edit residual"),
      input,
      value,
      button("Apply on continue", () => {
        if (input.value && value.value)
          send("debug_edit", {
            coordinate: Number(input.value),
            value: Number(value.value),
          });
      }),
    );
    right.append(editor);
  }
  grid.append(left, right);
  target.append(grid);
}
function renderProfiler() {
  const root = $("profiler");
  root.replaceChildren();
  const table = elem("table"),
    head = table.createTHead().insertRow();
  for (const t of [
    "Run",
    "First token (ms)",
    "Wall time (ms)",
    "Tokenizer steps",
  ])
    head.append(elem("th", t));
  const body = table.createTBody();
  state.view.runs.forEach((s, i) => {
    if (s) {
      const row = body.insertRow();
      for (const t of [
        runNames[i],
        s.first_token_ms,
        s.elapsed_ms,
        s.steps.length,
      ])
        row.insertCell().textContent = t;
    }
  });
  root.append(table);
  const active = state.view.runs[state.view.focus];
  if (active?.layer_profile?.length) {
    const details = elem("details");
    const title = elem(
      "summary",
      "CPU by layer · " + runNames[state.view.focus] + ", excluding pause",
    );
    const layers = elem("table"),
      header = layers.createTHead().insertRow(),
      rows = layers.createTBody();
    for (const text of ["Layer", "Calls", "Wall ms", "Attention ms", "MLP ms"])
      header.append(elem("th", text));
    active.layer_profile.forEach((sample, i) => {
      const row = rows.insertRow();
      for (const value of [
        i,
        sample.calls,
        fixed(sample.wall_us / 1000, 3),
        fixed(sample.attention_us / 1000, 3),
        fixed(sample.mlp_us / 1000, 3),
      ])
        row.insertCell().textContent = value;
    });
    details.append(title, layers);
    root.append(details);
  }
}
function renderProblems() {
  const root = $("problems");
  root.replaceChildren();
  for (const x of state.diagnostics)
    root.append(elem("p", x.time + "  " + x.message));
  if (!state.diagnostics.length) root.append(uiEl("p", "No problems."));
}
function renderAttentionSelection() {
  const root = $("attention-selection");
  root.replaceChildren();
  const select = (label, id, items, value, change) => {
    const field = uiEl("label", label),
      control = elem("select");
    control.id = id;
    control.setAttribute("aria-label", uiT(label));
    for (const [key, text] of items) {
      const option = elem("option", text);
      option.value = key;
      control.add(option);
    }
    if (!items.length) {
      const empty = uiEl(
        "option",
        id === "attention-run"
          ? "Run a model first"
          : "Select a recorded token",
      );
      empty.value = "";
      control.add(empty);
    }
    control.value = items.length ? String(value) : "";
    control.disabled = state.busy || !items.length || state.research === false;
    control.onchange = () => {
      state.attention = null;
      renderAttention();
      change(control.value);
    };
    field.append(control);
    root.append(field);
  };
  select(
    "Recorded run",
    "attention-run",
    state.view.runs.flatMap((r, i) => (r ? [[i, uiT(runNames[i])]] : [])),
    state.view.focus,
    (v) => send("focus_run", { slot: Number(v) }),
  );
  const run = state.view.runs[state.view.focus],
    current = state.view.current;
  const tokens = [
    ...(run?.input_tokens || []).map((t, i) => [
      "input:" + i,
      "↑ " + i + " · " + pieces(t.piece),
    ]),
    ...(run?.steps || []).map((t, i) => [
      "decode:" + i,
      "↓ " + i + " · " + pieces(t.piece),
    ]),
  ];
  select(
    "Captured token",
    "attention-token",
    tokens,
    current ? current.kind + ":" + current.index : "",
    (v) => {
      const [kind, index] = v.split(":");
      send("choose", {
        slot: state.view.focus,
        position: { kind, index: Number(index) },
      });
    },
  );
  select(
    "Layer",
    "attention-layer",
    Array.from({ length: state.model.layers }, (_, i) => [i, String(i)]),
    state.view.layer,
    (v) => send("layer", { index: Number(v) }),
  );
}
function renderAttention() {
  renderAttentionSelection();
  const root = $("attention-data");
  root.replaceChildren();
  if (!state.attention) {
    uiLabel(
      $("attention-caption"),
      "Select a recorded run and token, then capture attention for the selected layer.",
    );
    return;
  }
  const { a, b, primary } = state.attention;
  if (!a) return;
  $("attention-caption").textContent =
    "Layer " +
    a.layer +
    " · query " +
    a.position +
    " · " +
    a.rows.length +
    " query heads · " +
    a.kv_heads +
    " KV heads · " +
    a.keys.length +
    " keys";
  const heads = elem("select");
  heads.setAttribute("aria-label", "Attention head");
  for (let i = 0; i < a.rows.length; i++) {
    const o = elem("option", "Head " + i);
    o.value = i;
    heads.add(o);
  }
  const average = elem("option", "Average");
  average.value = "-1";
  heads.add(average);
  const panel = elem("div", null, "attention-grid");
  const mode = elem("select");
  mode.setAttribute("aria-label", "Attention comparison");
  for (const [name, value] of b
    ? [
        [runNames[0], "a"],
        [runNames[1], "b"],
        ["Δ (B − A)", "diff"],
      ]
    : [[runNames[primary], "a"]]) {
    const option = elem("option", name);
    option.value = value;
    mode.add(option);
  }
  const display = () => {
    panel.replaceChildren();
    const h = Number(heads.value);
    const head = (probe) =>
      h < 0
        ? probe.keys.map(
            (_, k) =>
              probe.rows.reduce((s, row) => s + row[k], 0) / probe.rows.length,
          )
        : probe.rows[h];
    const left = head(a),
      right = b ? head(b) : null;
    const weights =
      mode.value === "b"
        ? right
        : mode.value === "diff"
          ? right.map((w, i) => w - left[i])
          : left;
    const max = Math.max(0.0000001, ...weights.map(Math.abs));
    a.keys.forEach((key, i) => {
      const square = elem("div", pieces(key), "attention-token");
      const tint = weights[i] < 0 ? "228,119,46" : "36,95,232";
      square.style.backgroundColor =
        "rgba(" +
        tint +
        "," +
        (0.05 + (Math.abs(weights[i]) / max) * 0.75) +
        ")";
      if (Math.abs(weights[i]) / max > 0.55) square.style.color = "white";
      square.title = "Key " + i + " · " + fixed(weights[i], 6);
      panel.append(square);
    });
  };
  heads.onchange = mode.onchange = display;
  root.append(heads, mode, panel);
  display();
}
// One command registry powers menus, grouped dialogs and command search.
function showResearch() {
  workflowVisible(false);
  syncPaneControls();
  window.adapterExplorer?.enterExplorer();
}
function showAdaptation() {
  pythonFlow.open = true;
  workflowVisible(true);
  renderWorkflows(workflow.project);
}
function saveProject(asCopy = false) {
  if (pythonFlow.projectActive || (workflow.open && pythonFlow.open)) {
    pythonRequest(asCopy ? "project_as" : "project");
    return;
  }
  fRemember();
  send("save_runs", { prompt: prompt.value, current: !asCopy });
}
const idleReason = () =>
  state.busy ? "Wait for the current operation to finish." : null;
const modelReason = () =>
  idleReason() || (!state.loaded ? "Load a model first." : null);
const researchReason = () =>
  modelReason() ||
  (state.research === false ? "This model supports generation only." : null);
const promptReason = () =>
  researchReason() ||
  (!prompt.value.trim() ? "Enter a prompt in Explorer first." : null);
const runReason = () =>
  researchReason() ||
  (!state.view.runs[state.view.focus]
    ? "Generate or select an Explorer run first."
    : null);
const tokenReason = () =>
  runReason() ||
  (!state.view.current ? "Select a captured token first." : null);
const pairReason = () =>
  researchReason() ||
  (!state.view.runs[0] || !state.view.runs[1]
    ? "Generate both A and B runs first."
    : null);
const projectReason = () =>
  idleReason() || (!flow.project ? "Create or open a project first." : null);
function researchAction(action) {
  return () => {
    showResearch();
    action();
  };
}
function commandReason(action) {
  return action[3]?.reason?.() || null;
}
function invokeCommand(action) {
  if (!commandReason(action)) action[2]();
}
function commandGroup(title, group, note) {
  if (["comparison", "debug"].includes(group)) {
    showResearch();
    renderResearchPanel();
    revealInspector();
    const section = $("research-panel").querySelector(
      `[data-group="${group}"]`,
    );
    section.open = true;
    section.scrollIntoView?.({ block: "nearest" });
    return;
  }
  const rows = actions
    .filter((a) => a[3]?.group === group)
    .map((a) => menuCommand(a, true));
  showModal(title, [...(note ? [uiEl("p", note, "muted")] : []), ...rows]);
}
function newProjectDialog() {
  const root = elem("div", null, "new-project-form"),
    name = elem("input");
  name.id = "new-project-name";
  name.value = uiT("New project");
  name.maxLength = 90;
  name.required = true;
  const field = uiEl("label", "Project name");
  field.htmlFor = name.id;
  field.append(name);
  const model = elem("div", null, "new-project-model");
  model.append(
    uiEl("small", "Base model"),
    elem("strong", state.model.name || uiT("No model loaded")),
  );
  const note = elem("div", null, "new-project-note");
  note.append(
    uiEl(
      "p",
      "Save the current project before starting a new one. Model weights will stay loaded.",
    ),
    button("Save project as…", () => {
      closeModal();
      saveProject(true);
    }),
  );
  const footer = elem("div", null, "dialog-actions"),
    create = button(
      "Start new project",
      () => {
        if (!name.value.trim()) {
          name.focus();
          return;
        }
        send("new_workspace", { name: name.value.trim() });
      },
      "primary",
    );
  name.oninput = () => (create.disabled = !name.value.trim());
  name.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      create.click();
    }
  };
  footer.append(button("Cancel", closeModal), create);
  root.append(model, field, note, footer);
  showModal("New project", [root]);
  name.focus();
  name.select();
}

function modelInfo() {
  const rows = elem("dl", null, "model-facts");
  for (const [label, value] of [
    ["Model", state.model.name || uiT("No model loaded")],
    ["Revision", state.model.revision || "—"],
    ["Backend", state.model.backend || "—"],
    ["Layers", state.model.layers],
    ["Hidden size", state.model.width],
    [
      "Capabilities",
      state.research === false
        ? uiT("Text generation · research tools unavailable")
        : uiT("Generation + research tools"),
    ],
  ])
    rows.append(uiEl("dt", label), elem("dd", value ?? "—"));
  showModal("Model information", [rows]);
}
function shortcutsDialog() {
  const root = elem("div", null, "shortcut-guide"),
    search = elem("input");
  search.type = "search";
  uiAttr(search, "placeholder", "Filter shortcuts");
  uiAttr(search, "aria-label", "Filter shortcuts");
  const groups = [
    [
      "Project",
      [
        ["Ctrl+O", "Open project…"],
        ["Ctrl+S", "Save"],
        ["Ctrl+Shift+S", "Save project as…"],
        ["Ctrl+B", "Model layers"],
      ],
    ],
    [
      "Explorer",
      [
        ["F5", "Run B with breakpoints / Continue"],
        ["Shift+F5", "Stop"],
        ["F6", "Pause"],
        ["F9", "Toggle Layer Breakpoint"],
        ["F10", "Step Layer"],
        ["F11", "Step Into"],
      ],
    ],
    [
      "Navigation",
      [
        ["↑ / ↓", "Select menu item"],
        ["→ / ←", "Open / close submenu"],
        ["Enter", "Activate selected item"],
        ["Esc", "Close menu or dialog"],
      ],
    ],
  ];
  const list = elem("div");
  const render = () => {
    list.replaceChildren();
    const query = search.value.toLowerCase().trim();
    for (const [title, rows] of groups) {
      const matching = rows.filter(([keys, label]) =>
        (keys + " " + uiT(label)).toLowerCase().includes(query),
      );
      if (!matching.length) continue;
      const section = elem("section");
      section.append(uiEl("h3", title));
      for (const [keys, label] of matching) {
        const row = elem("div", null, "shortcut-row");
        row.append(uiEl("span", label), elem("kbd", keys));
        section.append(row);
      }
      list.append(section);
    }
    if (!list.childElementCount)
      list.append(uiEl("p", "No matching shortcuts.", "muted"));
  };
  search.oninput = render;
  render();
  root.append(
    search,
    uiEl(
      "p",
      "Research shortcuts work in Explorer. Stepping requires a paused run.",
      "muted",
    ),
    list,
  );
  showModal("Keyboard shortcuts", [root]);
}
function gettingStarted() {
  const root = elem("div", null, "getting-started");
  const section = (title, steps, open = false) => {
    const d = elem("details");
    d.open = open;
    d.append(uiEl("summary", title));
    const list = elem("ol");
    for (const text of steps) list.append(uiEl("li", text));
    d.append(list);
    root.append(d);
  };
  section(
    "1. Open a model and project",
    [
      "Open Model → Open model folder and select a directory with config.json, tokenizer files and Safetensors weights. Wait for Ready.",
      "For a quick test, use File → Open project to open manual-examples/01-tools-start.aml from the preview folder with Qwen2.5-0.5B-Instruct.",
      "Save with File → Save project as. AML stores project data, adapters and experiments; base model files stay separate.",
    ],
    true,
  );
  section("2. Inspect a prompt and compare runs", [
    "In Explorer → Research workspace, type a request. Tokenize splits it into tokens; Inspect runs the base model and records activations.",
    "Run Base and Run Edited use the same prompt and generation settings. Edited applies configured interventions. Open Experiment tools to adjust them; activation steering is not LoRA training.",
    "Select a recorded token and a model layer to inspect its vector. Output A/B shows both answers. Attention has run, token and layer selectors; click Capture attention after selecting them.",
    "Drag a panel grip to a docking area, or click it to choose a position. View → Reset Layout restores the default layout.",
  ]);
  section("3. Train and examine an adapter", [
    "Switch to Workflow. Task defines tools, a JSON schema, document answers or response style. For phone commands, choose Tool Calling and define each tool and its arguments.",
    "On Data, import or edit reviewed input/output examples. Include paraphrases, typos, refusals and ambiguous requests. Keep related paraphrases in one split; reserve unseen requests for the exam.",
    "On Fine-tuning, start training. The status panel immediately shows the stage and elapsed time. Expand Training log for progress and loss; save the log after completion.",
    "Exam and export compares the base model and adapter on held-out examples. Valid JSON only checks format: verify the tool, arguments and meaning too. Successful training does not mean acceptance passed.",
    "In Explorer, expand LoRA for the selected task. Open a trained lora_A or lora_B matrix to inspect dimensions and paged values.",
  ]);
  section("4. Save, export and try the result", [
    "Save AML to retain the adapter. On Exam and export, choose an available export option. Merged GGUF is intended for compatible local runtimes such as LM Studio.",
    "Test the exported model with the same contract and prompt formatting. A phone harness parses and validates tool calls, checks permissions and executes actions. AdaptML itself does not switch on a flashlight.",
    "If different wording breaks the answer, add reviewed variations to training data and rerun the held-out exam. Do not copy exam answers into training.",
  ]);
  showModal("Getting started", [root]);
}
function aboutDialog() {
  showModal("About AdaptML", [
    uiEl("h2", "AdaptML"),
    elem("p", "0.1.0"),
    uiEl("p", "Local text-model research and adaptation."),
    uiEl(
      "p",
      "Explore layers and tokens, define a task, evaluate responses, train on reviewed examples and export the result.",
    ),
    uiEl(
      "p",
      "Tool Calling prepares model responses for your harness. AdaptML does not execute tools in this workflow.",
      "muted",
    ),
  ]);
}
const actions = [
  [
    "New project…",
    "file",
    newProjectDialog,
    { reason: idleReason, section: "Project" },
  ],
  [
    "Open project…",
    "file",
    () => send("open_runs"),
    { reason: idleReason, shortcut: "Ctrl+O" },
  ],
  [
    "Save",
    "file",
    () => saveProject(),
    { reason: idleReason, shortcut: "Ctrl+S" },
  ],
  [
    "Save project as…",
    "file",
    () => saveProject(true),
    { reason: idleReason, shortcut: "Ctrl+Shift+S" },
  ],
  ["Recent projects…", "file", recentDialog, { reason: idleReason }],
  [
    "Recovery…",
    "file",
    () =>
      commandGroup(
        "Recovery…",
        "recovery",
        "Restore a saved session or an Explorer prompt draft.",
      ),
    { reason: idleReason, section: "Recovery" },
  ],
  ["Switch model…", "model", () => send("open_model"), { reason: idleReason }],
  ["Model information", "model", modelInfo],
  [
    "Generation Settings",
    null,
    focusGeneration,
    {
      group: "research",
      description: "Open generation controls in Explorer.",
      reason: modelReason,
      section: "Settings",
    },
  ],
  [
    "Inspect weight file…",
    null,
    researchAction(() => {
      pickTab("tensors");
      send("open_weights");
    }),
    {
      group: "research",
      reason: idleReason,
      description:
        "Browse tensors in a Safetensors file. Does not replace the loaded model.",
    },
  ],
  [
    "Workflow",
    "view",
    showAdaptation,
    { checked: () => workflow.open, section: "Workspace mode" },
  ],
  ["Explorer", "view", showResearch, { checked: () => !workflow.open }],
  [
    "Research panels…",
    "view",
    () =>
      commandGroup(
        "Research panels…",
        "panels",
        "Panels belong to Explorer. Choosing a panel opens that workspace.",
      ),
    { section: "Panels" },
  ],
  ["Reset Layout", "view", resetLayout],
  [
    "Run Base",
    null,
    researchAction(() => run(0, true)),
    { group: "research", reason: promptReason, section: "Explorer runs" },
  ],
  [
    "Run with Interventions",
    null,
    researchAction(() => run(1, true)),
    { group: "research", reason: promptReason },
  ],
  [
    "Reproduce Recorded Run",
    null,
    researchAction(() => send("replay")),
    { group: "research", reason: runReason },
  ],
  [
    "Compare runs…",
    null,
    () =>
      commandGroup(
        "Compare runs…",
        "comparison",
        "Compare recorded A/B runs and inspect their differences.",
      ),
    { group: "research", section: "Analysis" },
  ],
  [
    "Debug model…",
    null,
    () =>
      commandGroup(
        "Debug model…",
        "debug",
        "Inspect generation layer by layer in Explorer.",
      ),
    { group: "research" },
  ],
  [
    "Intervention Settings",
    null,
    researchAction(options),
    { group: "research", reason: researchReason },
  ],
  [
    "Experiment Script",
    null,
    researchAction(() => scriptDialog()),
    { group: "research", reason: researchReason },
  ],
  ["Getting started", "help", gettingStarted],
  ["Keyboard Shortcuts", "help", shortcutsDialog],
  ["About AdaptML", "help", aboutDialog, { section: "Application" }],
  [
    "Recover Last Session",
    null,
    () => send("recover"),
    {
      group: "recovery",
      reason: () =>
        idleReason() ||
        (!state.recent?.recovery ? "No recovery session available." : null),
    },
  ],
  [
    "Restore Last Draft",
    null,
    researchAction(() => send("restore_draft")),
    { group: "recovery", reason: idleReason },
  ],
  [
    "Model layers",
    null,
    () => {
      showResearch();
      workspace.classList.toggle("no-explorer");
      persistLayout();
    },
    {
      group: "panels",
      shortcut: "Ctrl+B",
      checked: () => !workspace.classList.contains("no-explorer"),
    },
  ],
  [
    "Token inspector",
    null,
    toggleInspector,
    { group: "panels", checked: () => !$("inspector").hidden },
  ],
  [
    "Show Output A/B",
    null,
    researchAction(() => openDock("output")),
    { group: "panels" },
  ],
  [
    "Attention",
    null,
    researchAction(() => pickTab("attention")),
    { group: "panels", reason: researchReason },
  ],
  [
    "Profiler",
    null,
    researchAction(() => openDock("profiler")),
    { group: "panels", reason: researchReason },
  ],
  [
    "Swap Explorer and Inspector",
    null,
    () => {
      showResearch();
      workspace.classList.toggle("inspector-left");
      revealInspector();
    },
    { group: "panels" },
  ],
  [
    "Run Example A/B",
    null,
    researchAction(() => send("example")),
    { reason: researchReason },
  ],
  [
    "Tokenize",
    null,
    researchAction(() =>
      send("tokenize", { prompt: prompt.value, formatted: state.formatted }),
    ),
    {
      reason: () =>
        modelReason() ||
        (!prompt.value.trim() ? "Enter a prompt in Explorer first." : null),
    },
  ],
  [
    "Fork Selected Run",
    null,
    researchAction(forkDialog),
    { group: "comparison", reason: runReason },
  ],
  [
    "Find First Divergence",
    null,
    researchAction(() => {
      send("first_difference");
      openDock("output");
    }),
    { group: "comparison", reason: pairReason },
  ],
  [
    "Compare on A’s Tokens",
    null,
    researchAction(() =>
      send("forced_comparison", { settings: settings(true) }),
    ),
    {
      group: "comparison",
      reason: () =>
        researchReason() ||
        (!state.view.runs[0]?.steps?.length ? "Generate run A first." : null),
    },
  ],
  [
    "Patch B from A",
    null,
    researchAction(patchDialog),
    {
      group: "comparison",
      reason: () =>
        researchReason() ||
        (!state.view.runs[0] ? "Generate run A first." : null),
    },
  ],
  [
    "Logit Lens",
    null,
    () => {
      revealInspector();
      send("lens");
    },
    {
      group: "comparison",
      reason: () =>
        researchReason() ||
        (!state.view.can_lens ? "Select a captured token first." : null),
    },
  ],
  [
    "Run with Breakpoints",
    null,
    researchAction(() => run(1, true, true)),
    { group: "debug", reason: promptReason, shortcut: "F5" },
  ],
  [
    "Pause",
    null,
    () => send("debug", { command: "pause" }),
    {
      group: "debug",
      reason: () =>
        !state.busy || state.paused ? "No running generation to pause." : null,
      shortcut: "F6",
    },
  ],
  [
    "Show Debugger",
    null,
    researchAction(() => openDock("debugger")),
    { group: "debug" },
  ],
  [
    "Toggle Layer Breakpoint",
    null,
    researchAction(() => send("breakpoint", { layer: state.view.layer })),
    { group: "debug", reason: researchReason, shortcut: "F9" },
  ],
  [
    "Conditional Breakpoint",
    null,
    researchAction(() => breakpointDialog(state.view.layer)),
    { group: "debug", reason: researchReason },
  ],
];
let openMenu, openSubmenu;
const menuSymbols = new Map([
  ["New project…", "add"],
  ["Open project…", "folder"],
  ["Save project as…", "save"],
  ["Recent projects…", "folder"],
  ["Import…", "folder-open"],
  ["Export…", "download"],
  ["Recovery…", "refresh"],
  ["Switch model…", "folder"],
  ["Model information", "cube"],
  ["Inspect weight file…", "cube"],
  ["Research panels…", "columns"],
  ["Compare runs…", "split"],
  ["Debug model…", "terminal"],
  ["Getting started", "manual"],
  ["About AdaptML", "logo"],
  ["Model layers", "cube"],
  ["Token inspector", "eye"],
  ["Project · AML…", "save"],
  ["Adaptation results…", "download"],
  ["Prompt · TXT…", "file"],
  ["Prompt · text…", "file"],
  ["Document · PDF / text…", "manual"],
  ["Output contract · JSON…", "file"],
  ["Scenarios · JSON…", "file"],
  ["Question dataset · JSONL…", "file"],
  ["Document adapter…", "cube"],
  ["Experiment plan · JSON…", "terminal"],
  ["New Workspace", "add green"],
  ["Open Workspace", "folder"],
  ["Save Workspace As", "save green"],
  ["Recent Workspaces", "folder"],
  ["Recover Last Session", "refresh green"],
  ["Restore Last Draft", "file"],
  ["Open Model", "cube violet"],
  ["Open Prompt", "folder-open"],
  ["Save Prompt", "save-document green"],
  ["Tokenize", "keys"],
  ["Generation Settings", "tune violet"],
  ["Toggle Explorer", "columns"],
  ["Toggle Inspector", "eye"],
  ["Show Output A/B", "split warm"],
  ["Show Debugger", "terminal"],
  ["Open Workflow", "folder violet"],
  ["Swap Explorer and Inspector", "columns violet"],
  ["Reset Layout", "refresh"],
  ["Open Model Folder", "folder"],
  ["Open SmolLM2 135M", "cube green"],
  ["Open Safetensors", "cube violet"],
  ["Run Base", "play green"],
  ["Run with Interventions", "play warm"],
  ["Run Example A/B", "split warm"],
  ["Fork Selected Run", "split violet"],
  ["Create Branch", "split violet"],
  ["Reproduce Recorded Run", "restart green"],
  ["Run with Breakpoints", "target red"],
  ["Pause", "pause red"],
  ["Toggle Layer Breakpoint", "target red"],
  ["Inspect Paused State", "eye"],
  ["Conditional Breakpoint", "target red"],
  ["Set conditional breakpoint", "target red"],
  ["Step Out", "terminal"],
  ["Run to Selected Layer", "target green"],
  ["Toggle breakpoint after layer", "target red"],
  ["Toggle breakpoint before layer", "target red"],
  ["Inspect layer", "eye"],
  ["Use layer for steering", "sliders violet"],
  ["Find First Divergence", "split warm"],
  ["Logit Lens", "search violet"],
  ["Attention", "eye"],
  ["Compare on A’s Tokens", "split warm"],
  ["Patch B from A", "sliders violet"],
  ["Run Patch", "play violet"],
  ["Intervention Settings", "sliders violet"],
  ["Profiler", "dial"],
  ["Export Steering Vector", "download green"],
  ["Experiment Script", "terminal violet"],
  ["Open Experiment Script", "folder violet"],
  ["Run Script", "play green"],
  ["Export Measurements", "download green"],
  ["Keyboard Shortcuts", "keys"],
]);
function commandButton(label, action) {
  const [glyph, color] = (menuSymbols.get(label) || "gear").split(" ");
  const b = button("", action, "menu-command");
  const badge = elem("span", null, "menu-icon " + (color || ""));
  badge.setAttribute("aria-hidden", "true");
  badge.append(icon(glyph));
  b.append(badge, uiEl("span", label));
  return b;
}
function closeMenu(restoreFocus = false) {
  closeSubmenu();
  if (!openMenu) return;
  const anchor = openMenu.anchor;
  openMenu.remove();
  openMenu = null;
  anchor?.setAttribute("aria-expanded", "false");
  if (restoreFocus) anchor?.focus();
}
function menuCommand(action, details = false) {
  const [label, , execute, meta = {}] = action,
    reason = commandReason(action);
  const b = commandButton(label, () => {
    closeMenu();
    if (details) closeModal();
    invokeCommand(action);
  });
  b.dataset.command = label;
  b.disabled = !!reason;
  b.querySelector(".menu-icon use").setAttribute(
    "href",
    "#" +
      (meta.checked
        ? meta.checked()
          ? "check"
          : "columns"
        : (
            menuSymbols.get(label) ||
            {
              file: "file",
              model: "cube",
              view: "columns",
              experiment: "play",
              help: "manual",
            }[action[1]] ||
            "gear"
          ).split(" ")[0]),
  );
  const text = b.querySelector("span:last-child");
  text.classList.add("menu-label");
  if (reason || meta.description) {
    text.append(uiEl("small", reason || meta.description, "menu-description"));
    uiAttr(b, "title", reason || meta.description);
  }
  if (meta.shortcut) b.append(elem("kbd", meta.shortcut));
  if (meta.checked) b.setAttribute("aria-pressed", String(meta.checked()));
  return b;
}
function showMenu(anchor, items) {
  closeMenu();
  const menu = elem("div", null, "menu-pop"),
    rect = anchor.getBoundingClientRect();
  menu.setAttribute("role", "menu");
  menu.setAttribute("aria-label", anchor.textContent.trim());
  menu.anchor = anchor;
  items.forEach((item) => {
    const action =
      typeof item[1] === "function" ? [item[0], null, item[1]] : item;
    if (action[3]?.section)
      menu.append(uiEl("div", action[3].section, "menu-section"));
    const b = menuCommand(action);
    b.setAttribute(
      "role",
      action[3]?.checked ? "menuitemcheckbox" : "menuitem",
    );
    if (action[3]?.checked)
      b.setAttribute("aria-checked", String(action[3].checked()));
    const children = submenuItems(action[0]);
    if (children) {
      b.setAttribute("aria-haspopup", "menu");
      b.setAttribute("aria-expanded", "false");
      b.append(elem("span", "›", "submenu-arrow"));
      b.onmouseenter = () => {
        if (!b.disabled) showSubmenu(b, submenuItems(action[0]));
      };
      b.onclick = (e) => {
        e.stopPropagation();
        if (!b.disabled) showSubmenu(b, submenuItems(action[0]), true);
      };
      b.onkeydown = (e) => {
        if (e.key === "ArrowRight" && !b.disabled) {
          e.preventDefault();
          e.stopPropagation();
          showSubmenu(b, submenuItems(action[0]), true);
        }
      };
    } else b.onmouseenter = () => closeSubmenu();
    b.tabIndex = -1;
    menu.append(b);
  });
  document.body.append(menu);
  openMenu = menu;
  anchor.setAttribute("aria-expanded", "true");
  menu.style.top =
    Math.max(
      4,
      Math.min(rect.bottom + 3, innerHeight - menu.offsetHeight - 8),
    ) + "px";
  menu.style.left =
    Math.max(4, Math.min(rect.left, innerWidth - menu.offsetWidth - 8)) + "px";
  menu.onkeydown = (e) => {
    const buttons = [...menu.querySelectorAll("button:not(:disabled)")],
      index = buttons.indexOf(document.activeElement);
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeMenu(true);
    } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
      e.preventDefault();
      e.stopPropagation();
      buttons[
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? buttons.length - 1
            : (index + (e.key === "ArrowDown" ? 1 : buttons.length - 1)) %
              buttons.length
      ]?.focus();
    } else if (
      ["ArrowLeft", "ArrowRight"].includes(e.key) &&
      anchor.dataset.menu
    ) {
      e.preventDefault();
      e.stopPropagation();
      const triggers = [...document.querySelectorAll("[data-menu]")],
        i = triggers.indexOf(anchor),
        next =
          triggers[
            (i + (e.key === "ArrowRight" ? 1 : triggers.length - 1)) %
              triggers.length
          ];
      next.click();
      openMenu?.querySelector("button:not(:disabled)")?.focus();
    }
  };
}
function recentItems() {
  const items = (state.recent?.items || []).map((item, index) => [
    item.name,
    null,
    () => send("open_recent", { index }),
    { description: item.path, reason: idleReason },
  ]);
  return items.length
    ? items
    : [
        [
          "No saved workspaces yet.",
          null,
          () => {},
          { reason: () => "No saved workspaces yet." },
        ],
      ];
}
function recentDialog() {
  showMenu(document.querySelector('[data-menu="file"]'), recentItems());
}
function submenuItems(label) {
  if (label === "Recent projects…") return recentItems();
  const group = { "Recovery…": "recovery", "Research panels…": "panels" }[
    label
  ];
  return group ? actions.filter((a) => a[3]?.group === group) : null;
}
function closeSubmenu(restore = false) {
  if (!openSubmenu) return;
  const anchor = openSubmenu.anchor;
  openSubmenu.remove();
  openSubmenu = null;
  anchor.setAttribute("aria-expanded", "false");
  if (restore) anchor.focus();
}
function showSubmenu(anchor, items, focus = false) {
  if (openSubmenu?.anchor === anchor) {
    if (focus) openSubmenu.querySelector("button:not(:disabled)")?.focus();
    return;
  }
  closeSubmenu();
  const menu = elem("div", null, "menu-pop submenu");
  menu.anchor = anchor;
  menu.setAttribute("role", "menu");
  menu.setAttribute("aria-label", anchor.textContent.trim());
  for (const action of items) {
    const b = menuCommand(action);
    b.setAttribute("role", "menuitem");
    b.tabIndex = -1;
    menu.append(b);
  }
  document.body.append(menu);
  openSubmenu = menu;
  anchor.setAttribute("aria-expanded", "true");
  const rect = anchor.getBoundingClientRect();
  menu.style.left =
    Math.max(
      4,
      rect.right + menu.offsetWidth > innerWidth - 4
        ? rect.left - menu.offsetWidth
        : rect.right - 2,
    ) + "px";
  menu.style.top =
    Math.max(4, Math.min(rect.top, innerHeight - menu.offsetHeight - 4)) + "px";
  menu.onkeydown = (e) => {
    const buttons = [...menu.querySelectorAll("button:not(:disabled)")],
      i = buttons.indexOf(document.activeElement);
    if (["Escape", "ArrowLeft"].includes(e.key)) {
      e.preventDefault();
      e.stopPropagation();
      closeSubmenu(true);
    } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
      e.preventDefault();
      e.stopPropagation();
      buttons[
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? buttons.length - 1
            : (i + (e.key === "ArrowDown" ? 1 : buttons.length - 1)) %
              buttons.length
      ]?.focus();
    }
  };
  if (focus) menu.querySelector("button:not(:disabled)")?.focus();
}
function layerMenu(anchor, layer) {
  showMenu(anchor, [
    [
      "Toggle breakpoint after layer",
      () => send("breakpoint", { layer, before: false }),
    ],
    [
      "Toggle breakpoint before layer",
      () => send("breakpoint", { layer, before: true }),
    ],
    ["Set conditional breakpoint", () => breakpointDialog(layer)],
    [
      "Inspect layer",
      () => {
        send("layer", { index: layer });
        revealInspector();
      },
    ],
    [
      "Use layer for steering",
      () => {
        $("target-layer").value = String(layer);
        revealInspector();
      },
    ],
  ]);
}
function breakpointDialog(layer) {
  const stage = elem("select");
  for (const [text, value] of [
    ["After layer", "output"],
    ["Before layer", "input"],
  ]) {
    const option = elem("option", text);
    option.value = value;
    stage.add(option);
  }
  const field = elem("input");
  field.type = "text";
  field.maxLength = 150;
  field.placeholder = "activation.norm > 10";
  const fill = () => {
    field.value =
      state.breakpoints.find(
        (p) => p[0] === layer && p[1] === stage.value,
      )?.[2] || "";
  };
  stage.onchange = fill;
  fill();
  const apply = commandButton("Conditional Breakpoint", () => {
    send("breakpoint", {
      layer,
      before: stage.value === "input",
      condition: field.value.trim(),
    });
    closeModal();
  });
  showModal("Breakpoint · Layer " + layer, [
    stage,
    field,
    uiEl(
      "small",
      "Examples: activation.norm > 10 · step.index == 2 · activation.has_nan == true",
      "muted",
    ),
    apply,
  ]);
}
function patchDialog() {
  const alpha = elem("input");
  alpha.type = "number";
  alpha.min = 0;
  alpha.max = 1;
  alpha.step = 0.05;
  alpha.value = 1;
  const field = uiEl(
    "label",
    "Patch strength (1 = copy, fractional = interpolate)",
  );
  field.append(alpha);
  showModal("Activation Patch", [
    elem(
      "p",
      "Copy the residual output from A at the selected token position and layer " +
        state.view.layer +
        ". Prefix tokens are kept aligned.",
    ),
    field,
    commandButton("Run Patch", () => {
      if (!alpha.reportValidity() || alpha.value === "") return;
      send("patch", { settings: settings(true), alpha: Number(alpha.value) });
      closeModal();
    }),
  ]);
}
function forkDialog() {
  const selected = state.view.runs[state.view.focus];
  if (!selected) return;
  const name = elem("input");
  name.type = "text";
  name.maxLength = 48;
  name.value = "Trial " + ((state.view.branches?.length || 0) + 1);
  showModal("Fork experiment", [
    uiEl(
      "p",
      "Keep the selected run in Experiments. The next B run will be recorded as its child.",
    ),
    name,
    commandButton("Create Branch", () => {
      if (name.value.trim()) {
        send("fork", { name: name.value });
        closeModal();
      }
    }),
  ]);
}
function scriptDialog(text) {
  const field = elem("textarea");
  field.rows = 13;
  field.className = "script-source";
  field.spellcheck = false;
  field.setAttribute("aria-label", "Experiment script");
  field.value =
    text ||
    JSON.stringify(
      {
        prompt: "What is the capital of France? Answer in one word.",
        target_id: state.model.script_target?.id ?? 0,
        layers: [Math.min(14, Math.max(0, state.model.layers - 1))],
        mode: { op: "steering", concept: "Поэтичность", strengths: [0, 1.5] },
      },
      null,
      2,
    );
  const run = commandButton("Run Script", () => {
    send("execute_script", { text: field.value });
    closeModal();
  });
  run.disabled = true;
  const preview = elem("p", null, "muted");
  preview.setAttribute("role", "status");
  window.scriptPreview = (data) => {
    if (data.text !== field.value) return;
    run.disabled = state.busy || !state.loaded || !data.valid;
    preview.textContent = data.valid
      ? `${uiT("Target token")} ${data.id}: ${JSON.stringify(data.piece)}`
      : uiT(data.error);
  };
  field.oninput = () => {
    run.disabled = true;
    send("preview_script", { text: field.value });
  };
  send("preview_script", { text: field.value });
  showModal("Experiment Script", [
    uiEl(
      "small",
      "Local JSON plan · 24 measurements maximum · steering, ablation or patch",
      "muted",
    ),
    field,
    preview,
    run,
  ]);
}
function renderScriptReport(report) {
  const table = elem("table"),
    head = table.createTHead().insertRow();
  for (const text of [
    "Layer",
    "Weight",
    "Target p",
    "Target logit",
    "Chosen ID",
    "Time (ms)",
  ])
    head.append(elem("th", text));
  const body = table.createTBody();
  for (const row of report.rows) {
    const r = body.insertRow();
    for (const v of [
      row.layer,
      fixed(row.strength, 2),
      fixed(row.target_probability, 6),
      fixed(row.target_logit, 4),
      row.chosen_id,
      row.elapsed_ms,
    ])
      r.insertCell().textContent = v;
  }
  showModal("Experiment Measurements", [
    elem(
      "p",
      report.rows.length +
        " / " +
        report.planned +
        " completed" +
        (report.cancelled ? " · cancelled" : ""),
    ),
    table,
    commandButton("Export Measurements", () => {
      closeModal();
      send("export_script");
    }),
  ]);
}

document.querySelectorAll("[data-menu]").forEach((trigger) => {
  trigger.setAttribute("aria-haspopup", "menu");
  trigger.setAttribute("aria-expanded", "false");
  trigger.onclick = (e) => {
    e.stopPropagation();
    if (openMenu?.anchor === trigger) {
      closeMenu();
      return;
    }
    showMenu(
      trigger,
      actions.filter((x) => x[1] === trigger.dataset.menu),
    );
  };
  trigger.onmouseenter = () => {
    if (openMenu?.anchor?.dataset.menu && openMenu.anchor !== trigger)
      showMenu(
        trigger,
        actions.filter((x) => x[1] === trigger.dataset.menu),
      );
  };
  trigger.onkeydown = (e) => {
    if (["ArrowDown", "ArrowUp"].includes(e.key)) {
      e.preventDefault();
      if (openMenu?.anchor !== trigger) trigger.click();
      const buttons = openMenu?.querySelectorAll("button:not(:disabled)");
      buttons?.[e.key === "ArrowDown" ? 0 : buttons.length - 1]?.focus();
    }
  };
});
document.addEventListener("click", (e) => {
  if (openMenu && !e.target.closest(".menu-pop")) closeMenu();
});
window.addEventListener("resize", () => closeMenu());
document.addEventListener("languagechange", () => {
  closeMenu();
  updatePlot();
  renderResults();
  $("variance").textContent = state.view.explained
    ? uiT("Explained variance") +
      " · " +
      state.view.explained.map((v) => fixed(v * 100, 1) + "%").join(" / ")
    : "";
  window.renderWorkflows?.(workflow.project);
});
document
  .querySelectorAll("[data-dock]")
  .forEach((b) => (b.onclick = () => openDock(b.dataset.dock)));
$("toggle-dock").onclick = () => {
  if ($("dock-content").hidden) openDock(state.dock);
  else {
    setDock(false);
    persistLayout();
  }
};
$("toggle-explorer").onclick = showResearch;
$("close-inspector").onclick = () => {
  setInspector(false);
  persistLayout();
};
$("comparison-mode").onchange = updatePlot;
$("attention-load").onclick = () => {
  if (!tokenReason()) send("attention");
};
$("debug-pause").onclick = () => send("debug", { command: "pause" });
$("debug-restart").onclick = () => send("replay");
$("debug-layer").onclick = () => send("debug", { command: "layer" });
$("debug-into").onclick = () => send("debug", { command: "into" });
$("debug-token").onclick = () => send("debug", { command: "token" });
document.addEventListener("keydown", (e) => {
  if ($("switch-model-dialog").open) return;
  let execute;
  if (
    e.ctrlKey &&
    (e.code === "KeyO" || (!e.code && e.key.toLowerCase() === "o")) &&
    !state.busy
  )
    execute = () => send("open_runs");
  else if (
    e.ctrlKey &&
    (e.code === "KeyS" || (!e.code && e.key.toLowerCase() === "s")) &&
    !state.busy
  )
    execute = () => saveProject(e.shiftKey);
  else if (
    e.ctrlKey &&
    (e.code === "KeyB" || (!e.code && e.key.toLowerCase() === "b"))
  )
    execute = toggleExplorer;
  else if (e.key === "Escape" && openMenu) {
    closeMenu(true);
    e.preventDefault();
    return;
  } else if (!workflow.open && !$("modal").open) {
    if (e.key === "F5")
      execute = e.shiftKey
        ? () => {
            if (state.busy) send("cancel");
          }
        : state.paused
          ? () => send("debug", { command: "continue" })
          : () => {
              if (!promptReason()) run(1, true, true);
            };
    else if (e.key === "F6" && state.busy && !state.paused)
      execute = () => send("debug", { command: "pause" });
    else if (e.key === "F9" && !researchReason())
      execute = () => send("breakpoint", { layer: state.view.layer });
    else if (e.key === "F10" && state.paused)
      execute = () => send("debug", { command: "layer" });
    else if (e.key === "F11" && state.paused)
      execute = () => send("debug", { command: "into" });
  }
  if (execute) {
    e.preventDefault();
    execute();
  }
});
function resetLayout() {
  workflowVisible(false);
  applyLayout({});
  pickTab("console");
  persistLayout();
}
const workspace = $("workspace");
const layoutSizes = {
  python_sidebar_width: "--py-sidebar-width",
  python_log_height: "--py-log-height",
  left: "--left",
  right: "--right",
  workflow: "--workflow",
  dock: "--dock",
  prompt_height: "--prompt-height",
  tokens_height: "--tokens-height",
};
const foldedPanels = {
  tree_hidden: "tree",
  runs_hidden: "runs",
  prompt_hidden: "prompt-content",
  tokens_hidden: "tokens-content",
  activation_hidden: "activation-content",
};
const foldButtons = new Map(
  [...document.querySelectorAll("[data-fold]")].map((b) => [b.dataset.fold, b]),
);

function setPanel(id, open) {
  $(id).hidden = !open;
  foldButtons.get(id).setAttribute("aria-expanded", String(open));
}
for (const [id, b] of foldButtons)
  b.onclick = () => {
    setPanel(id, $(id).hidden);
    persistLayout();
  };
function setPromptExpanded(expanded) {
  $("prompt-editor").classList.toggle("big", expanded);
}
const activationCard = $("activation-card"),
  activationHome = activationCard.parentNode,
  activationNext = activationCard.nextSibling;
function setPlotExpanded(expanded) {
  const dialog = $("plot-expanded"),
    control = $("expand-plot");
  if (expanded) {
    setPanel("activation-content", true);
    dialog.append(activationCard);
    if (!dialog.open) dialog.showModal();
  } else {
    if (dialog.open) dialog.close();
    activationHome.insertBefore(activationCard, activationNext);
    $("plot-tooltip").hidden = true;
  }
  control.setAttribute("aria-expanded", String(expanded));
  foldButtons.get("activation-content").disabled = expanded;
  uiAttr(
    control,
    "title",
    expanded ? "Restore activation space · Esc" : "Expand activation space",
  );
  uiAttr(
    control,
    "aria-label",
    expanded ? "Restore activation space · Esc" : "Expand activation space",
  );
  control
    .querySelector("use")
    .setAttribute("href", expanded ? "#contract" : "#expand");
  control.focus({ preventScroll: true });
}
$("expand-plot").onclick = () => setPlotExpanded(!$("plot-expanded").open);
$("plot-expanded").addEventListener("cancel", (e) => {
  e.preventDefault();
  setPlotExpanded(false);
});
$("plot-expanded").addEventListener("close", () => {
  if (activationCard.parentNode === $("plot-expanded")) setPlotExpanded(false);
});
function setDock(open) {
  workspace.classList.toggle("dock-open", open);
  $("dock-content").hidden = !open;
  $("toggle-dock").setAttribute("aria-expanded", String(open));
}
function syncPaneControls() {
  window.workspaceGuide?.refresh();
  const adapting = workspace.classList.contains("knowledge-open");
  $("toggle-explorer").setAttribute("aria-pressed", String(!adapting));
  $("knowledge-toggle").setAttribute("aria-pressed", String(adapting));
}
function setInspector(open) {
  $("inspector").hidden = !open;
  workspace.classList.toggle("inspector-open", open);
  syncPaneControls();
}
function toggleExplorer() {
  if (workspace.classList.contains("knowledge-open")) {
    workflowVisible(false);
    workspace.classList.remove("no-explorer");
  } else workspace.classList.toggle("no-explorer");
  syncPaneControls();
  persistLayout();
}
function persistLayout() {
  const layout = {
    research_layout_version: 1,
    inspector_left: workspace.classList.contains("inspector-left"),
    inspector_visible: !$("inspector").hidden,
    explorer_hidden: workspace.classList.contains("no-explorer"),
    dock_visible: !$("dock-content").hidden,
  };
  for (const key of [
    "dock_top",
    "activation_first",
    "center_side_by_side",
    "experiments_first",
  ])
    layout[key] = workspace.classList.contains(key.replaceAll("_", "-"));
  for (const [key, property] of Object.entries(layoutSizes)) {
    layout[key] =
      Number.parseInt(workspace.style.getPropertyValue(property), 10) || null;
  }
  for (const [key, id] of Object.entries(foldedPanels))
    layout[key] = $(id).hidden;
  send("save_layout", { layout });
}
function applyLayout(layout) {
  for (const key of [
    "dock_top",
    "activation_first",
    "center_side_by_side",
    "experiments_first",
  ])
    workspace.classList.toggle(key.replaceAll("_", "-"), !!layout[key]);
  for (const [key, property] of Object.entries(layoutSizes)) {
    if (Number.isFinite(layout[key]))
      workspace.style.setProperty(property, layout[key] + "px");
    else workspace.style.removeProperty(property);
  }
  workspace.classList.toggle(
    "inspector-left",
    layout.research_layout_version === 1 && !!layout.inspector_left,
  );
  workspace.classList.toggle("no-explorer", !!layout.explorer_hidden);
  setInspector(!!layout.inspector_visible);
  setDock(!!layout.dock_visible);
  setPromptExpanded(false);
  for (const [key, id] of Object.entries(foldedPanels))
    setPanel(id, !layout[key]);
}
function resizeHandle(id, key, { min, max, fraction, direction, prepare }) {
  const handle = $(id),
    target = $(handle.getAttribute("aria-controls")),
    property = layoutSizes[key];
  const vertical = handle.getAttribute("aria-orientation") === "vertical";
  const upper = () =>
    Math.max(
      min,
      Math.floor(
        Math.min(max, (vertical ? innerWidth : innerHeight) * fraction),
      ),
    );
  const size = () =>
    vertical
      ? target.getBoundingClientRect().width
      : target.getBoundingClientRect().height;
  const coordinate = (e) => (vertical ? e.clientX : e.clientY);
  const sync = () => {
    handle.setAttribute("aria-valuemax", String(upper()));
    handle.setAttribute("aria-valuenow", String(Math.round(size() || min)));
  };
  const resize = (value) => {
    prepare?.();
    workspace.style.setProperty(
      property,
      Math.round(Math.max(min, Math.min(upper(), value))) + "px",
    );
    sync();
  };
  handle.title =
    handle.getAttribute("aria-label") +
    " · потяните или используйте стрелки · двойной щелчок сбрасывает размер";
  handle.setAttribute("aria-valuemin", String(min));
  let drag;
  handle.onpointerdown = (e) => {
    if (e.button !== 0) return;
    drag = {
      pointer: e.pointerId,
      start: coordinate(e),
      size: size(),
      changed: false,
    };
    handle.focus({ preventScroll: true });
    handle.setPointerCapture(e.pointerId);
    handle.classList.add("dragging");
    e.preventDefault();
  };
  handle.onpointermove = (e) => {
    if (drag?.pointer !== e.pointerId) return;
    const delta = coordinate(e) - drag.start;
    if (!delta && !drag.changed) return;
    resize(drag.size + delta * direction());
    drag.changed = true;
  };
  handle.onlostpointercapture = () => {
    if (drag?.changed) persistLayout();
    drag = null;
    handle.classList.remove("dragging");
  };
  handle.onkeydown = (e) => {
    const increase = vertical ? "ArrowRight" : "ArrowDown",
      decrease = vertical ? "ArrowLeft" : "ArrowUp";
    if (![increase, decrease, "Home", "End"].includes(e.key)) return;
    const step = e.shiftKey ? 32 : 8;
    resize(
      e.key === "Home"
        ? min
        : e.key === "End"
          ? upper()
          : size() + (e.key === increase ? step : -step) * direction(),
    );
    e.preventDefault();
    persistLayout();
  };
  handle.ondblclick = () => {
    prepare?.();
    workspace.style.removeProperty(property);
    sync();
    persistLayout();
  };
  sync();
  new ResizeObserver(sync).observe(target);
}
const inspectorOnLeft = () =>
  workspace.classList.contains("inspector-left") &&
  !workspace.classList.contains("knowledge-open");
resizeHandle("explorer-split", "left", {
  min: 140,
  max: 520,
  fraction: 0.32,
  direction: () => (inspectorOnLeft() ? -1 : 1),
});
resizeHandle("inspector-split", "right", {
  min: 180,
  max: 580,
  fraction: 0.35,
  direction: () => (inspectorOnLeft() ? 1 : -1),
});
resizeHandle("workflow-split", "workflow", {
  min: 255,
  max: 580,
  fraction: 0.38,
  direction: () => -1,
});
resizeHandle("dock-split", "dock", {
  min: 90,
  max: 540,
  fraction: 0.48,
  direction: () => (workspace.classList.contains("dock-top") ? 1 : -1),
});
resizeHandle("prompt-split", "prompt_height", {
  min: 42,
  max: 480,
  fraction: 0.68,
  direction: () => 1,
  prepare: () => setPromptExpanded(false),
});
resizeHandle("tokens-split", "tokens_height", {
  min: 38,
  max: 470,
  fraction: 0.64,
  direction: () => 1,
});
renderProblems();

function renderResearchPanel() {
  const panel = $("research-panel"),
    opened = [...panel.querySelectorAll("details[open]")].map(
      (d) => d.dataset.group,
    );
  panel.replaceChildren();
  for (const [group, title] of [
    ["comparison", "Compare runs…"],
    ["debug", "Debug model…"],
  ]) {
    const section = elem("details");
    section.dataset.group = group;
    section.open = opened.includes(group);
    section.append(uiEl("summary", title));
    for (const action of actions.filter((a) => a[3]?.group === group))
      section.append(menuCommand(action));
    panel.append(section);
  }
  for (const name of ["Experiment Script"]) {
    const action = actions.find((a) => a[0] === name);
    panel.append(menuCommand(action));
  }
}

function inspectAdapterMatrix(kind, matrix, offset) {
  if (state.busy || state.adapterProject?.available === false) return;
  state.adapterRequest = {
    kind,
    matrix,
    offset,
    project: state.adapterProject?.name,
  };
  state.adapterTensor = null;
  showResearch();
  pickTab("tensors");
  $("tensor-sample").replaceChildren(uiEl("p", "Loading adapter matrix…"));
  send("workflow", {
    operation: "adapter_matrix",
    data: { kind, matrix, offset },
  });
}
function renderAdapterMatrix(page) {
  uiLabel($("weights-path"), `${page.project} · ${page.kind} · LoRA`);
  const list = $("tensor-list");
  list.replaceChildren();
  const row = list.insertRow();
  for (const value of [
    page.matrix.includes(":")
      ? page.matrix.replace(
          /:([ab])$/,
          (_, side) => ".lora_" + side.toUpperCase(),
        )
      : `lm_head.lora_${page.matrix.toUpperCase()}`,
    page.dtype,
    page.shape.join(" × "),
  ])
    row.insertCell().textContent = value;
  const area = $("tensor-sample");
  area.replaceChildren(
    uiEl(
      "p",
      "Adapter matrices are a correction to base weights: ΔW = (alpha / rank) × B × A.",
    ),
    elem("p", `SHA-256: ${page.fingerprint}`),
    elem(
      "p",
      `scale=${page.scale} · ${page.offset}–${page.offset + page.data.length - 1} / ${page.total}`,
    ),
  );
  const controls = elem("div", null, "fw-actions"),
    previous = button(uiT("Previous"), () =>
      inspectAdapterMatrix(
        page.kind,
        page.matrix,
        Math.max(0, page.offset - 64),
      ),
    ),
    next = button(uiT("Next"), () =>
      inspectAdapterMatrix(page.kind, page.matrix, page.offset + 64),
    );
  previous.disabled = page.offset === 0;
  next.disabled = page.offset + page.data.length >= page.total;
  const offset = elem("input");
  offset.type = "number";
  offset.min = 0;
  offset.max = page.total - 1;
  offset.step = 1;
  offset.value = page.offset;
  offset.setAttribute("aria-label", uiT("Matrix offset"));
  const go = button(uiT("Go to value"), () => {
    if (offset.reportValidity() && offset.value !== "")
      inspectAdapterMatrix(page.kind, page.matrix, Number(offset.value));
  });
  controls.append(previous, next, offset, go);
  area.append(controls);
  const table = elem("table"),
    head = table.createTHead().insertRow();
  for (const name of ["Row", "Column", "Value"]) head.append(uiEl("th", name));
  page.data.forEach((value, i) => {
    const index = page.offset + i,
      r = table.insertRow();
    for (const v of [
      Math.floor(index / page.shape[1]),
      index % page.shape[1],
      String(value),
    ])
      r.insertCell().textContent = v;
  });
  area.append(table);
}

uiLabel(document.querySelector('[data-tab="console"]'), "Research workspace");

// Docking uses constrained slots so panels cannot disappear outside the window.
function panelPositions(panel) {
  if (["explorer", "inspector"].includes(panel)) return ["left", "right"];
  if (["prompt", "activation"].includes(panel))
    return ["top", "bottom", "left", "right"];
  return ["top", "bottom"];
}
function movePanel(panel, position) {
  if (workflow.open || !panelPositions(panel).includes(position)) return;
  if (["explorer", "inspector"].includes(panel)) {
    workspace.classList.toggle(
      "inspector-left",
      panel === "inspector" ? position === "left" : position === "right",
    );
    if (panel === "inspector") setInspector(true);
    else workspace.classList.remove("no-explorer");
  } else if (panel === "dock")
    workspace.classList.toggle("dock-top", position === "top");
  else if (panel === "experiments")
    workspace.classList.toggle("experiments-first", position === "top");
  else {
    workspace.classList.toggle(
      "center-side-by-side",
      ["left", "right"].includes(position),
    );
    const first = ["top", "left"].includes(position);
    workspace.classList.toggle(
      "activation-first",
      panel === "activation" ? first : !first,
    );
  }
  persistLayout();
  requestAnimationFrame(updatePlot);
}
function clearPanelDrag() {
  document.querySelector(".panel-drop-zones")?.remove();
  document.body.classList.remove("panel-dragging");
}
function beginPanelDrag(panel) {
  clearPanelDrag();
  const zones = elem("div", null, "panel-drop-zones");
  const target = ["prompt", "activation"].includes(panel)
    ? $("console")
    : panel === "experiments"
      ? $("explorer")
      : workspace;
  const rect = target.getBoundingClientRect();
  Object.assign(zones.style, {
    left: rect.left + "px",
    top: rect.top + "px",
    width: rect.width + "px",
    height: rect.height + "px",
  });
  for (const position of panelPositions(panel)) {
    const zone = uiEl(
      "div",
      {
        left: "Dock left",
        right: "Dock right",
        top: "Dock above",
        bottom: "Dock below",
      }[position],
      "panel-drop-zone " + position,
    );
    zone.dataset.position = position;
    zone.ondragover = (e) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
      zone.classList.add("over");
    };
    zone.ondragleave = () => zone.classList.remove("over");
    zone.ondrop = (e) => {
      e.preventDefault();
      movePanel(panel, position);
      clearPanelDrag();
    };
    zones.append(zone);
  }
  document.body.append(zones);
  document.body.classList.add("panel-dragging");
}
for (const [panel, selector] of [
  ["explorer", "#explorer .section-head"],
  ["experiments", "#explorer .runs .section-head"],
  ["inspector", "#inspector .section-head"],
  ["prompt", ".prompt-actions"],
  ["activation", ".chart-header"],
  ["dock", ".dock-bar"],
]) {
  const head = document.querySelector(selector),
    grip = button(
      "⋮⋮",
      () =>
        showMenu(
          grip,
          panelPositions(panel).map((position) => [
            {
              left: "Dock left",
              right: "Dock right",
              top: "Dock above",
              bottom: "Dock below",
            }[position],
            () => movePanel(panel, position),
          ]),
        ),
      "panel-grip",
    );
  grip.draggable = true;
  grip.dataset.panel = panel;
  uiAttr(grip, "title", "Drag to dock · click for positions");
  uiAttr(grip, "aria-label", "Move panel");
  grip.ondragstart = (e) => {
    if (workflow.open) {
      e.preventDefault();
      return;
    }
    e.dataTransfer.setData("text/plain", panel);
    e.dataTransfer.effectAllowed = "move";
    beginPanelDrag(panel);
  };
  grip.ondragend = clearPanelDrag;
  head.prepend(grip);
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") clearPanelDrag();
});
window.addEventListener("resize", clearPanelDrag);

uiLabel($("run-b").querySelector("span"), "Run Edited");

// One editor and one analysis area; settings stay in the docked inspector.
$("show-activations").onclick = () => setVisualization("activations");
$("show-attention").onclick = () => setVisualization("attention");
$("run-settings").append($("generation-toolbar"));
const generationActions = document.querySelector(".generation-actions");
document.querySelector(".input-head").append(generationActions);
const fields = document.querySelector(".generation-fields"),
  advanced = elem("details", null, "generation-advanced");
advanced.append(uiEl("summary", "Advanced generation"));
for (const label of [...fields.children].slice(2)) advanced.append(label);
$("generation-toolbar").append(advanced);
const intervention = $("target-layer").closest("details");
intervention.classList.add("intervention-card");
$("run-settings").after(intervention);
$("inspector").append($("research-panel"));
$("previous-layer").onclick = () =>
  send("layer", { index: Math.max(0, state.view.layer - 1) });
$("next-layer").onclick = () =>
  send("layer", {
    index: Math.min(state.model.layers - 1, state.view.layer + 1),
  });
const settingsBox = elem("details");
settingsBox.id = "generation-settings-box";
settingsBox.append(uiEl("summary", "Generation Settings"));
$("inspector").append(settingsBox);
settingsBox.append($("run-settings"));
intervention.open = false;
$("inspector").append(intervention);
const gear = button("⚙", focusGeneration);
gear.title = uiT("Generation Settings");
gear.setAttribute("aria-label", gear.title);
generationActions.append(gear);
document.querySelector(".chart-tools").prepend($("comparison-mode"));
renderResearchPanel();
for (const [selector, key] of [
  ["#inspector .section-head strong", "Token inspector"],
  ["#run-settings h2", "Next run"],
  ["#run-settings p", "Settings apply when you run the model again."],
  [".inspector-divider", "Selected token"],
  ["#show-activations", "Activations"],
  ["#show-attention", "Attention"],
])
  uiLabel(document.querySelector(selector), key);
setInspector(false);

uiLabel(
  document.querySelector('.chart-header [data-fold="activation-content"]'),
  "Model analysis",
);
setVisualization("activations");
