"use strict";
const ts = {
  project: null,
  tab: "playground",
  text: "Открой входную дверь",
  environment: "simulation",
  debug: false,
  useAdapter: false,
  report: null,
  status: "Ready",
  busy: false,
};
const tsSend = (operation, data = {}) =>
  send("tool_studio", { operation, data });
const tsButton = (label, fn, primary = false) => {
  const b = button(label, fn, primary ? "primary" : "");
  b.disabled = state.busy;
  return b;
};
function tsOpen() {
  workflowVisible(true);
}
$("ts-save").onclick = () => send("save_runs", { prompt: prompt.value });
$("ts-stop").onclick = () => send("cancel");
document.querySelectorAll("[data-ts-tab]").forEach(
  (b) =>
    (b.onclick = () => {
      ts.tab = b.dataset.tsTab;
      tsRender();
    }),
);
function tsField(label, input) {
  const box = elem("label", label, "ts-field");
  box.append(input);
  return box;
}
function tsSection(title) {
  const box = elem("section", null, "ts-card");
  box.append(elem("h2", title));
  return box;
}
function tsSelect(items, value) {
  const s = wfSelect(items, value);
  s.disabled = state.busy;
  return s;
}
function tsData(title, value) {
  const d = elem("details", null, "ts-data");
  d.append(
    elem("summary", title),
    elem(
      "pre",
      typeof value === "string" ? value : JSON.stringify(value, null, 2),
    ),
  );
  return d;
}
function tsStudio() {
  return ts.project?.tool_studio || { tools: [], cases: [] };
}
function tsRender() {
  if ($("tool-studio").hidden) return;
  $("ts-project-name").textContent = ts.project?.name || "No project";
  document
    .querySelectorAll("[data-ts-tab]")
    .forEach((b) => b.classList.toggle("selected", b.dataset.tsTab === ts.tab));
  $("ts-status").textContent = ts.status;
  $("ts-stop").disabled = !state.busy;
  $("ts-save").disabled = state.busy;
  const root = $("ts-content");
  root.replaceChildren();
  if (!ts.project) {
    root.append(elem("p", "Open a project to configure tools."));
    return;
  }
  if (ts.tab === "tools") tsTools(root);
  else if (ts.tab === "tests") tsTests(root);
  else tsPlayground(root);
}
function tsTools(root) {
  const top = elem("div", null, "ts-row");
  top.append(
    elem(
      "p",
      "Expose only the functions this project needs. Names, types and docstrings are read without running the file.",
    ),
    tsButton("Add Python file…", () => tsSend("import"), true),
  );
  root.append(top);
  for (const tool of tsStudio().tools) {
    const box = tsSection(tool.name),
      enabled = elem("input");
    enabled.type = "checkbox";
    enabled.checked = tool.enabled;
    enabled.disabled = state.busy;
    enabled.onchange = () =>
      tsSend("configure", { name: tool.name, enabled: enabled.checked });
    const policy = tsSelect(
      [
        ["ask", "Ask before running"],
        ["auto", "Run automatically"],
      ],
      tool.confirm ? "ask" : "auto",
    );
    if (tool.source) policy.disabled = true;
    policy.onchange = () =>
      tsSend("configure", { name: tool.name, confirm: policy.value === "ask" });
    const description = elem("textarea");
    description.value = tool.description;
    description.rows = 2;
    description.maxLength = 1500;
    description.disabled = state.busy;
    box.append(
      wfButtons(
        tsField("Enabled", enabled),
        elem(
          "span",
          tool.source ? "Connected · Python file" : "Simulation · built-in",
        ),
        tsField("Execution", policy),
      ),
      tsField("Description supplied to the model", description),
      tsButton("Save description", () =>
        tsSend("configure", {
          name: tool.name,
          description: description.value,
        }),
      ),
      tsData("Arguments", tool.parameters),
    );
    if (tool.source)
      box.append(
        elem(
          "p",
          "Connected calls require confirmation. Approving a call runs this Python file with the permissions of your user account.",
          "ts-note",
        ),
        tsData("Python source", tool.source),
      );
    root.append(box);
  }
}
function tsPlayground(root) {
  const controls = elem("div", null, "ts-row");
  const environment = tsSelect(
    [
      ["simulation", "Simulation"],
      ["connected", "Connected"],
    ],
    ts.environment,
  );
  environment.onchange = () => {
    ts.environment = environment.value;
    tsRender();
  };
  const mode = tsSelect(
    [
      ["run", "Run"],
      ["debug", "Debug"],
    ],
    ts.debug ? "debug" : "run",
  );
  mode.onchange = () => (ts.debug = mode.value === "debug");
  const adapter = tsSelect(
    [
      ["base", "Base model"],
      ...(ts.project.adapter ? [["adapter", "Adapted model"]] : []),
    ],
    ts.useAdapter ? "adapter" : "base",
  );
  adapter.onchange = () => (ts.useAdapter = adapter.value === "adapter");
  controls.append(
    tsField("Environment", environment),
    tsField("Execution mode", mode),
    tsField("Model", adapter),
    tsButton("Reset simulation", () => tsSend("reset")),
  );
  root.append(controls);
  root.append(
    elem(
      "p",
      ts.environment === "simulation"
        ? "Virtual devices only. Run executes permitted calls; Debug pauses before every call."
        : "Imported Python functions only. Each call requires approval. Built-in virtual devices are not connected to physical hardware.",
      "ts-note",
    ),
  );
  root.append(
    elem(
      "p",
      "One function call per request. Review the call before approving an action.",
      "ts-note",
    ),
  );
  const grid = elem("div", null, "ts-grid"),
    conversation = tsSection("Try a request"),
    side = tsSection("Available tools");
  const request = elem("textarea");
  request.rows = 3;
  request.value = ts.text;
  request.maxLength = 600;
  request.setAttribute("aria-label", "Tool request");
  request.disabled = state.busy;
  request.oninput = () => (ts.text = request.value);
  const run = tsButton(
    "Run",
    () => {
      ts.report = null;
      tsSend("run", {
        text: ts.text,
        environment: ts.environment,
        debug: ts.debug,
        use_adapter: ts.useAdapter,
      });
    },
    true,
  );
  run.disabled = state.busy || !state.loaded;
  conversation.append(request, wfButtons(run));
  if (ts.environment === "simulation")
    conversation.append(
      wfButtons(
        ...[
          "Открой входную дверь",
          "Входная дверь открыта?",
          "Выключи свет на кухне",
        ].map((text) =>
          tsButton(text, () => {
            ts.text = text;
            request.value = text;
          }),
        ),
      ),
    );
  const active = tsStudio().tools.filter(
    (t) => t.enabled && Boolean(t.source) === (ts.environment === "connected"),
  );
  for (const t of active) {
    const item = elem("div", null, "ts-tool");
    item.append(
      elem("strong", t.name),
      elem("span", t.confirm || t.source ? "Approval required" : "Automatic"),
      elem("p", t.description),
    );
    side.append(item);
  }
  if (!active.length)
    side.append(
      elem(
        "p",
        "No enabled functions. Add a Python file in Tools and select its functions.",
      ),
    );
  if (ts.environment === "simulation") {
    const h = ts.project.home;
    const summary = elem("div", null, "ts-state");
    for (const text of [
      "Door: " + (h?.door_open ? "open" : "closed"),
      "Kitchen: " + (h?.lights?.kitchen ? "on" : "off"),
      "Hall: " + (h?.lights?.hall ? "on" : "off"),
    ])
      summary.append(elem("span", text));
    side.prepend(summary);
    side.append(tsData("Current simulated state", h));
  }
  grid.append(conversation, side);
  root.append(grid);
  const session = ts.project.tool_session;
  if (!session) return;
  const trace = tsSection(
    "Latest request · " + session.phase.replaceAll("_", " "),
  );
  trace.append(elem("p", session.text));
  const d = session.decision;
  if (d?.name) {
    trace.append(
      elem(
        "code",
        d.name +
          "(" +
          Object.entries(d.arguments || {})
            .map(([k, v]) => k + "=" + JSON.stringify(v))
            .join(", ") +
          ")",
        "ts-call",
      ),
    );
  }
  if (session.phase === "pending") {
    trace.append(
      elem(
        "p",
        session.environment === "connected"
          ? "Execute runs the selected Python file and function. It may change connected systems. Reject performs no execution."
          : "The model proposed this call. No action has run yet.",
        "ts-note",
      ),
    );
    trace.append(
      wfButtons(
        tsButton(
          "Execute",
          () => tsSend("execute", { use_adapter: ts.useAdapter }),
          true,
        ),
        tsButton("Reject", () => tsSend("reject")),
      ),
    );
    const t = tsStudio().tools.find((t) => t.name === d?.name);
    if (t?.source) trace.append(tsData("Review Python source", t.source));
  }
  if (session.result !== null)
    trace.append(tsData("Function result", session.result));
  if (session.reply) {
    const answer = elem("div", null, "ts-answer");
    answer.append(elem("strong", "Assistant"), elem("p", session.reply));
    trace.append(answer);
  }
  if (session.error) trace.append(elem("p", session.error, "ts-error"));
  trace.append(
    tsData("Raw model output", session.raw),
    wfButtons(
      tsButton("Correct · save example", () =>
        tsCaseDialog(session.text, d || { reply: "" }),
      ),
      tsButton("Fix…", () => tsCaseDialog(session.text, d || { reply: "" })),
    ),
  );
  conversation.append(trace);
}
function tsDecisionEditor(expected) {
  const root = elem("div", null, "ts-decision-editor");
  const kind = wfSelect(
    [
      ["reply", "Reply / clarify without a call"],
      ...tsStudio().tools.map((t) => [t.name, t.name]),
    ],
    expected?.name || "reply",
  );
  const inputs = elem("div");
  let fields = {};
  const render = () => {
    inputs.replaceChildren();
    fields = {};
    if (kind.value === "reply") {
      const r = elem("textarea");
      r.rows = 2;
      r.value = typeof expected?.reply === "string" ? expected.reply : "";
      r.placeholder =
        "Expected wording for training; leave blank to test any reply without a call";
      fields.reply = r;
      inputs.append(tsField("Expected reply", r));
      return;
    }
    const tool = tsStudio().tools.find((t) => t.name === kind.value);
    for (const [name, p] of Object.entries(tool.parameters.properties)) {
      let input;
      const v =
        expected?.name === kind.value ? expected.arguments?.[name] : p.default;
      if (p.enum)
        input = wfSelect(
          [["", "Select…"], ...p.enum.map((v) => [String(v), String(v)])],
          v === undefined ? "" : String(v),
        );
      else if (p.type === "boolean")
        input = wfSelect(
          [
            ["", "Select…"],
            ["true", "true"],
            ["false", "false"],
          ],
          v === undefined ? "" : String(v),
        );
      else {
        input = elem("input");
        input.type = ["number", "integer"].includes(p.type) ? "number" : "text";
        input.value = v ?? "";
      }
      fields[name] = input;
      inputs.append(
        tsField(
          name +
            (tool.parameters.required?.includes(name) ? " *" : " (optional)"),
          input,
        ),
      );
    }
  };
  kind.onchange = render;
  render();
  root.append(tsField("Expected behavior", kind), inputs);
  return {
    root,
    value: () => {
      if (kind.value === "reply")
        return { reply: fields.reply.value.trim() || true };
      const tool = tsStudio().tools.find((t) => t.name === kind.value),
        args = {};
      for (const [name, input] of Object.entries(fields)) {
        if (input.value === "") continue;
        const p = tool.parameters.properties[name];
        args[name] =
          p.type === "boolean"
            ? input.value === "true"
            : ["integer", "number"].includes(p.type)
              ? Number(input.value)
              : input.value;
      }
      return { name: kind.value, arguments: args };
    },
  };
}
function tsCaseDialog(text = "", expected = { reply: true }, index = null) {
  const phrase = elem("textarea");
  phrase.rows = 2;
  phrase.value = text;
  phrase.setAttribute("aria-label", "Example request");
  const split = wfSelect(
    [
      ["train", "Training example"],
      ["test", "Held-out test"],
    ],
    index === null ? "train" : tsStudio().cases[index].split,
  );
  const environment = wfSelect(
    [
      ["simulation", "Simulation"],
      ["connected", "Connected"],
    ],
    index === null
      ? ts.environment
      : tsStudio().cases[index].environment || "simulation",
  );
  const editor = tsDecisionEditor(expected);
  showModal(index === null ? "Save reviewed example" : "Edit example", [
    tsField("Request", phrase),
    editor.root,
    tsField("Environment", environment),
    tsField("Use for", split),
    elem(
      "p",
      "Test prompts are excluded from training. Use different requests for training and held-out tests.",
    ),
    tsButton(
      "Save example",
      () => {
        tsSend("save_case", {
          index,
          case: {
            text: phrase.value.trim(),
            expected: editor.value(),
            split: split.value,
            environment: environment.value,
          },
        });
        closeModal();
      },
      true,
    ),
  ]);
}
function tsTests(root) {
  const cases = tsStudio().cases;
  root.append(
    elem(
      "p",
      "Evaluate model decisions on held-out requests. Built-in calls run against fresh simulated state; connected Python functions are never executed by this test runner.",
      "ts-note",
    ),
    wfButtons(
      tsButton("Add example…", () => tsCaseDialog()),
      tsButton("Run tests", () => tsSend("evaluate"), true),
    ),
  );
  const table = elem("table", null, "ts-table"),
    head = table.createTHead().insertRow();
  for (const t of ["Request", "Expected behavior", "Split", "Actions"])
    head.append(elem("th", t));
  const body = table.createTBody();
  cases.forEach((c, i) => {
    const r = body.insertRow();
    r.insertCell().textContent = c.text;
    r.insertCell().textContent = c.expected.name
      ? c.expected.name + " " + JSON.stringify(c.expected.arguments)
      : "Reply / clarify";
    r.insertCell().textContent = c.split;
    r.insertCell().append(
      tsButton("Edit", () => tsCaseDialog(c.text, c.expected, i)),
      tsButton("Remove", () => tsSend("delete_case", { index: i })),
    );
  });
  root.append(table);
  if (ts.report) {
    const report = tsSection("Evaluation results");
    for (const row of ts.report.rows) {
      const box = elem("div", null, "ts-test-result");
      box.append(elem("strong", row.text));
      for (const key of ["base", "adapter"]) {
        const result = row[key];
        if (!result) continue;
        box.append(
          elem(
            "p",
            `${key}: ${result.pass ? "PASS" : "FAIL"} · tool ${result.tool_ok ? "✓" : "✗"} · arguments ${result.arguments_ok ? "✓" : "✗"}${result.state_ok === undefined ? "" : " · state " + (result.state_ok ? "✓" : "✗")}`,
          ),
          tsData("Details · " + key, result),
        );
      }
      report.append(box);
    }
    root.append(report);
  }
  const train = tsSection("Optional · Train adapter");
  const quantization = wfSelect(
    [
      ["none", "LoRA · full-precision base"],
      ["nf4", "QLoRA · 4-bit NF4 base"],
    ],
    "none",
  );
  train.append(
    elem(
      "p",
      "Train LoRA or QLoRA across the transformer attention layers, then compare Base and Adapter on held-out tests. Only adapter matrices are trained. Training does not execute tools.",
    ),
    elem(
      "p",
      `${cases.filter((c) => c.split === "train").length} training examples · ${cases.filter((c) => c.split === "test").length} held-out tests`,
    ),
    tsButton("Train adapter", () =>
      showModal("Train adapter", [
        tsField("Training method", quantization),
        elem(
          "p",
          "Train a new adapter from the Training examples? An existing project adapter will be replaced on success.",
        ),
        tsButton(
          "Train",
          () => {
            closeModal();
            tsSend("train", {
              config: { mode: "standard", quantization: quantization.value },
            });
          },
          true,
        ),
      ]),
    ),
  );
  if (ts.project.adapter)
    train.append(tsData("Training report", ts.project.adapter.report));
  root.append(train);
}
window.toolEvent = (event, data) => {
  if (event === "knowledge") {
    if (ts.project?.name !== data?.name) {
      ts.report = null;
      ts.useAdapter = false;
    }
    ts.project = data;
    tsRender();
    if (data?.tool_session)
      $("ts-content")
        .querySelector(".ts-call")
        ?.scrollIntoView?.({ block: "nearest" });
  } else if (event === "knowledge_open" && ts.project?.tool_studio) {
    tsOpen();
  } else if (event === "tool_open") tsOpen();
  else if (event === "status") {
    const changed = ts.busy !== !!data.busy;
    ts.busy = !!data.busy;
    ts.status = data.message;
    $("ts-status").textContent = data.message;
    $("ts-status").classList.toggle("ts-error", !!data.error);
    $("ts-stop").disabled = !data.busy;
    if (changed) tsRender();
  } else if (event === "tool_evaluation") {
    ts.report = data;
    ts.tab = "tests";
    tsRender();
  } else if (event === "tool_trained") {
    ts.tab = "tests";
    tsSend("evaluate");
  } else if (event === "tool_import") {
    const choices = [];
    const rows = data.map((t) => {
      const check = elem("input");
      check.type = "checkbox";
      check.checked = true;
      choices.push([t.name, check]);
      return tsField(t.name + " — " + t.description, check);
    });
    showModal("Select Python functions", [
      elem(
        "p",
        "Declarations inspected without executing this file. Selected functions will require Connected mode and approval before execution.",
      ),
      ...rows,
      tsData("Python source", data[0]?.source || ""),
      tsButton(
        "Add selected functions",
        () => {
          tsSend("accept_import", {
            names: choices.filter(([, c]) => c.checked).map(([n]) => n),
          });
          closeModal();
          ts.tab = "tools";
        },
        true,
      ),
    ]);
  }
};
