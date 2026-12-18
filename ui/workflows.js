"use strict";
// Four task-specific workflows, sharing the loaded model and Explorer.
const flow = {
  kind: "documents",
  step: "documents",
  page: null,
  search: [],
  drafts: {},
  forms: {},
  adapted: {},
  split: "test",
  status: "",
  project: null,
};
let workflowClock,
  workflowStarted = 0,
  workflowStage = "",
  workflowDone = null,
  workflowTotal = null;
const freshPythonFlow = () => ({
  open: true,
  examples: [],
  title: "",
  queued: false,
  source: "",
  running: false,
  log: [],
  settings: {
    task: "text",
    model: "",
    dataset: "",
    output: "",
    question: "question",
    answer: "answer",
    operation: "train",
    quantization: "none",
    seed: 42,
    clip: 1,
    skip_empty: true,
    epochs: 1,
    rank: 4,
    learning_rate: 0.0002,
    warmup_ratio: 0.05,
  },
});
let pythonFlow = freshPythonFlow();

const flowNames = {
  documents: "Document Chat",
  tools: "Tool Calling",
  structured: "Structured Output",
  behavior: "Response Behavior",
};
const workflowSteps = [
  ["setup", "Task"],
  ["scenarios", "Data"],
  ["train", "Fine-tuning"],
  ["evaluate", "Exam and export"],
];
const flowSteps = Object.fromEntries(
  Object.keys(flowNames).map((kind) => [kind, workflowSteps]),
);
// Older AML routes migrate without changing project contents.
function fRoute(step) {
  return (
    {
      documents: "scenarios",
      search: "scenarios",
      chat: "evaluate",
      playground: "evaluate",
      export: "evaluate",
    }[step] || (workflowSteps.some(([id]) => id === step) ? step : "setup")
  );
}
function fLegacy(main, step) {
  const previous = flow.step;
  try {
    flow.step = step;
    fDocumentContent(main);
  } finally {
    flow.step = previous;
  }
}
function fSection(main, title, render, open = false) {
  const key = flow.kind + ":" + title;
  flow.sections ??= {};
  const content = elem("div");
  render(content);
  const section = fDetails(title, content);
  section.open = flow.sections[key] ?? open;
  section.ontoggle = () => {
    flow.sections[key] = section.open;
  };
  main.append(section);
  return section;
}

const flowGoals = {
  documents:
    "Answer from documents, cite the source, and acknowledge missing information.",
  tools:
    "Produce the correct tool request and arguments in your contract. Execution belongs to your harness.",
  structured: "Return data that matches your schema and the expected values.",
  behavior:
    "Follow your response requirements. Review meaning as well as measurable rules.",
};
const flowHints = {
  documents: "Import sources and check their extracted text.",
  search: "Check retrieval before generating an answer.",
  chat: "Ask a question and verify the answer against its source.",
  setup: "Define the instructions and output your application expects.",
  scenarios: "Keep training examples and held-out checks separate.",
  playground: "Try a request. Inspect the original response and its checks.",
  evaluate: "Measure the base model and compare it with your adapter.",
  train: "Train on reviewed examples, then measure the result.",
  export: "Save the project or export a model artifact.",
};
const fSend = (operation, data = {}) =>
  send("workflow", { operation, data: { kind: flow.kind, ...data } });
const fTask = () =>
  flow.project?.workflows?.tasks?.[flow.kind] || {
    instructions: "",
    schema: { type: "object", properties: {}, additionalProperties: false },
    format: flow.kind === "behavior" ? "text" : "json",
    rules: { contains: [], excludes: [], max_chars: null },
    cases: [],
    history: [],
    reports: [],
    step: "setup",
    draft: "",
  };
const fClone = (x) => JSON.parse(JSON.stringify(x));
function fButton(label, action, primary = false, compute = false) {
  const b = button(label, action, primary ? "primary" : "");
  uiLabel(b, label);
  uiTip(b, label);
  b.dataset.flowAction = "true";
  if (compute) b.dataset.flowCompute = "true";
  b.disabled =
    state.busy || (compute && (!workflow.ready || state.research === false));
  return b;
}
function fInspect(label) {
  const b = fButton(label, () => fSend("inspect"));
  if (!flow.project?.workflow_inspect_ready) {
    b.dataset.unavailable = "true";
    b.disabled = true;
    b.title = "Generate a response in this session to inspect its activations.";
  }
  return b;
}
function fRow(...items) {
  const d = elem("div", null, "fw-actions");
  d.append(...items);
  return d;
}
function fCard(title, ...items) {
  const d = elem("section", null, "fw-card");
  d.append(uiTip(uiEl("h2", title), title, true), ...items);
  return d;
}
function fNote(text) {
  return uiEl("p", text, "fw-note");
}
function fField(label, input) {
  const d = elem("label", null, "fw-field"),
    caption = uiEl("span", label);
  uiTip(caption, label, true);
  d.append(caption, input);
  return d;
}
function fArea(value, rows = 7, label = "") {
  const d = elem("textarea", null, "fw-editor");
  d.value = value;
  d.rows = rows;
  d.spellcheck = false;
  if (label) uiAttr(d, "aria-label", label);
  return d;
}
function fRaw(title, value, open = false) {
  const d = elem("details", null, "fw-raw");
  d.open = open;
  const pre = elem(
    "pre",
    typeof value === "string" ? value : JSON.stringify(value, null, 2),
  );
  d.append(uiEl("summary", title), pre);
  return d;
}
function fUpdateButtons() {
  document
    .querySelectorAll("[data-flow-action]")
    .forEach(
      (b) =>
        (b.disabled =
          state.busy ||
          !!flow.training?.active ||
          b.dataset.unavailable === "true" ||
          (b.dataset.flowCompute &&
            (!workflow.ready || state.research === false))),
    );
  const stop = $("fw-stop");
  if (stop) {
    stop.disabled = !state.busy;
    stop.hidden = !state.busy;
  }
}
function fSaveTask(task) {
  const t = fClone(task);
  delete t.revision;
  delete t.adapter;
  flow.savingModal = $("modal").open;
  fSend("save", { task: t });
}
function fError(error) {
  const message = String(error.message || error);
  if ($("modal").open) {
    let alert = $("fw-dialog-error");
    if (!alert) {
      alert = elem("p", null, "fw-alert error");
      alert.id = "fw-dialog-error";
      alert.setAttribute("role", "alert");
      $("modal-body").prepend(alert);
    }
    uiLabel(alert, message);
  } else showModal("Check input", [uiEl("p", message)]);
}
function fDraft() {
  return (
    flow.drafts[flow.kind] ??
    (flow.kind === "documents"
      ? flow.project?.workflows?.document_question
      : fTask().draft) ??
    ""
  );
}
function fRemember() {
  if (!flow.project) return;
  const draft = fDraft();
  if (flow.kind === "documents")
    fSend("document_state", { question: draft, step: flow.step });
  else fSend("state", { draft, step: flow.step });
}
function fChoose(kind) {
  fRemember();
  flow.page = kind === "documents" ? flow.page : null;
  fSend("select", { kind });
}
function fStep(step) {
  const reveal = {
    export: "Save and export",
    playground: "Try a request",
    chat: "Try a request",
    search: "Check source retrieval",
  }[step];
  if (reveal) {
    flow.sections ??= {};
    flow.sections[flow.kind + ":" + reveal] = true;
  }
  flow.step = fRoute(step);
  if (flow.step === "evaluate") flow.split = "test";
  step = flow.step;
  if (flow.project) {
    if (flow.kind === "documents") flow.project.workflows.document_step = step;
    else fTask().step = step;
  }
  fRemember();
  renderWorkflows(flow.project);
}
function fBadge(label) {
  const b = uiEl("span", label, "fw-badge");
  if (/failed|invalid|mismatch/i.test(label)) b.classList.add("error");
  else if (/passed|valid$/i.test(label)) b.classList.add("success");
  else if (/required|pending/i.test(label)) b.classList.add("warning");
  return b;
}
function fDetails(title, ...content) {
  const d = elem("details", null, "fw-help");
  d.append(uiEl("summary", title), ...content);
  return d;
}

function fTrainingLog(message) {
  const job = flow.training;
  if (!job) return;
  const line = `${new Date().toISOString()}  ${message}`;
  job.entries.push(line);
  if (job.entries.length > 300) job.entries.shift();
  try {
    localStorage.setItem("adaptml-training-log", JSON.stringify(job));
  } catch {}
}
function fRestoreTraining() {
  try {
    const raw = localStorage.getItem("adaptml-training-log");
    if (!raw || raw.length > 250000) return;
    const job = JSON.parse(raw);
    if (
      !Array.isArray(job.entries) ||
      !job.entries.every((x) => typeof x === "string") ||
      !Number.isFinite(job.started)
    )
      return;
    flow.training = job;
    if (job.active) {
      job.active = false;
      job.outcome = "Training session interrupted";
      job.ended = Date.now();
      fTrainingLog("Training session interrupted");
    }
  } catch {}
}
function fTrainingText() {
  const j = flow.training;
  return j
    ? `${j.project} · ${j.kind}\n${JSON.stringify(j.config)}\n${j.entries.join("\n")}`
    : "";
}
function fRenderTrainingMonitor() {
  const box = $("fw-training-monitor"),
    j = flow.training;
  if (!box) return;
  box.replaceChildren();
  box.hidden = !j;
  if (!j) return;
  const line = elem("div", null, "fw-training-line"),
    title = uiEl("strong", j.outcome || "Training in progress");
  title.setAttribute("role", "status");
  line.append(
    title,
    elem("span", `${j.project} · ${uiT(flowNames[j.kind] || j.kind)}`),
  );
  const elapsed = elem(
    "span",
    `${Math.max(0, Math.floor(((j.ended || Date.now()) - j.started) / 1000))} s`,
  );
  elapsed.id = "fw-training-elapsed";
  line.append(elapsed);
  if (j.active) {
    const stop = button(uiT("Stop"), () => {
      fTrainingLog("Cancellation requested");
      send("cancel");
    });
    stop.disabled = !state.busy;
    line.append(stop);
  }
  box.append(line);
  if (j.active) {
    const bar = elem("progress");
    bar.setAttribute("aria-label", uiT("Current training stage"));
    if (j.total > 0) {
      bar.max = j.total;
      bar.value = j.done;
    }
    box.append(
      bar,
      fNote(
        j.stage
          ? `${uiT(j.stage)}${j.total > 0 ? ` · ${j.done}/${j.total}` : ""}`
          : "Starting training…",
      ),
    );
  }
  const log = fDetails("Training log", elem("pre", fTrainingText()));
  log.open = !!flow.trainingLogOpen;
  log.ontoggle = () => (flow.trainingLogOpen = log.open);
  const save = button(uiT("Save training log…"), () =>
    send("save_training_log", { text: fTrainingText() }),
  );
  save.disabled = state.busy || j.active;
  log.append(save);
  box.append(log);
  box.classList.toggle("fw-training-error", j.outcome === "Training failed");
}
function fStartTraining(config, documents) {
  if (state.busy || flow.training?.active) return;
  closeModal();
  flow.training = {
    project: flow.project.name,
    kind: flow.kind,
    config,
    started: Date.now(),
    active: true,
    receivedBusy: false,
    entries: [],
    outcome: "Starting training…",
    stage: "",
    done: 0,
    total: 0,
  };
  fTrainingLog(`Start · ${JSON.stringify(config)}`);
  fRenderTrainingMonitor();
  fUpdateButtons();
  clearInterval(flow.trainingTimer);
  flow.trainingTimer = setInterval(() => {
    const e = $("fw-training-elapsed");
    if (e && flow.training?.active)
      e.textContent = `${Math.floor((Date.now() - flow.training.started) / 1000)} s`;
  }, 1000);
  if (documents) send("knowledge_train", { config });
  else fSend("train", { config });
}
function fTrainingEvent(event, data) {
  const j = flow.training;
  if (!j?.active) return;
  if (event === "knowledge_progress" && data) {
    j.stage = data.stage;
    j.done = data.done;
    j.total = data.total;
    j.outcome = "Training in progress";
    fTrainingLog(`${data.stage} · ${data.done}/${data.total}`);
    fRenderTrainingMonitor();
  }
  if (event !== "status") return;
  if (data.busy) {
    j.receivedBusy = true;
    fRenderTrainingMonitor();
    return;
  }
  if (!j.receivedBusy && !data.error) return;
  j.active = false;
  j.ended = Date.now();
  j.outcome = data.error
    ? "Training failed"
    : /stopped|cancel|отмен|останов/i.test(data.message)
      ? "Training stopped"
      : "Adapter trained";
  fTrainingLog(`${j.outcome}: ${data.message}`);
  if (j.outcome === "Adapter trained") {
    const report =
      j.kind === "documents"
        ? flow.project?.adapter?.report
        : flow.project?.workflows?.tasks?.[j.kind]?.adapter?.report;
    if (report) fTrainingLog(JSON.stringify(report));
  }
  clearInterval(flow.trainingTimer);
  fRenderTrainingMonitor();
  fUpdateButtons();
}

window.renderWorkflows = function (project) {
  if (flow.projectKey !== project?.name) {
    flow.projectKey = project?.name;
    flow.page = null;
    flow.search = [];
    flow.forms = {};
    flow.drafts = {};
    flow.pageRequested = null;
    flow.sections = {};
  }
  flow.project = project;
  if (project) {
    flow.kind =
      project.workflows?.active ||
      (project.tool_studio ? "tools" : "documents");
  }
  if (!flowNames[flow.kind]) flow.kind = "documents";
  const stored =
    flow.kind === "documents"
      ? project?.workflows?.document_step
      : fTask().step;
  flow.legacyStep = stored;
  flow.step = fRoute(stored);
  if (!flowSteps[flow.kind].some(([s]) => s === flow.step))
    flow.step = flowSteps[flow.kind][0][0];
  document.querySelector(".knowledge-header").replaceChildren();
  const projectName = $("project-name");
  if (project) projectName.textContent = project.name;
  else uiLabel(projectName, "New project");
  if (pythonFlow.open && pythonFlow.title)
    projectName.textContent = pythonFlow.title;
  projectName.title = projectName.textContent;
  const root = $("knowledge-body");
  root.replaceChildren();
  root.classList.add("fw-root");
  root.classList.toggle("python-workbench", pythonFlow.open);
  if (pythonFlow.open) {
    renderPythonWorkflow(root);
    return;
  }
  const tabs = fRow(
    button("← workflow.py", () => showAdaptation()),
    uiEl("strong", flowNames[flow.kind]),
  );
  const layout = elem("div", null, "fw-layout"),
    rail = elem("nav", null, "fw-steps"),
    main = elem("main", null, "fw-main");
  uiAttr(rail, "aria-label", "Workflow steps");
  const steps = flowSteps[flow.kind],
    stepIndex = steps.findIndex(([s]) => s === flow.step);
  steps.forEach(([step, name], i) => {
    const b = fButton("", () => fStep(step));
    uiTip(b, name);
    b.dataset.flowStep = step;
    b.classList.toggle("selected", flow.step === step);
    if (flow.step === step) b.setAttribute("aria-current", "step");
    b.append(
      elem("span", String(i + 1), "fw-step-number"),
      uiEl("strong", name),
    );
    rail.append(b);
  });
  const heading = elem("div", null, "fw-page-heading"),
    title = elem("div"),
    summary = elem("div", null, "fw-summary");
  title.append(
    uiTip(uiEl("h1", steps[stepIndex][1]), steps[stepIndex][1], true),
    fNote(
      {
        setup: "Define the result you expect from the model.",
        scenarios:
          "Prepare reviewed training examples and separate exam cases.",
        train: "Train on examples, then check whether the answers improved.",
        evaluate:
          "Check held-out cases, review failures and export the result.",
      }[flow.step],
    ),
  );
  const task = fTask(),
    report = task.reports?.at(-1);
  if (flow.kind !== "documents") {
    const current =
      report?.metric_version === "adaptml-contract-v2" &&
      report?.revision === task.revision &&
      report?.adapter === (task.adapter?.fingerprint ?? null);
    summary.append(
      fBadge(
        !report
          ? "Not evaluated"
          : !current
            ? "Recheck required"
            : report.split !== "test"
              ? "Validation only"
              : fReportState(report),
      ),
    );
    summary.append(
      fNote(
        `${task.cases.filter((c) => c.split === "train").length} train · ${task.cases.filter((c) => c.split === "validation").length} validation · ${task.cases.filter((c) => c.split === "test").length} test`,
      ),
    );
  } else
    summary.append(
      fBadge(
        project?.report
          ? project.report.metric_version === "adaptml-docqa-v2"
            ? "Evaluation available"
            : "Recheck required"
          : "Not evaluated",
      ),
    );
  uiAttr(summary, "title", flowGoals[flow.kind]);
  heading.append(title, summary);
  main.append(heading);
  if (!project) {
    main.append(
      fCard(
        "Start a project",
        fNote(
          "Choose a task above. Model weights stay loaded when switching workflows.",
        ),
        fRow(
          fButton(
            "Create project",
            () => fSend("select", { kind: flow.kind }),
            true,
          ),
          fButton("Open AML…", () => send("open_runs")),
        ),
      ),
    );
  } else if (flow.kind === "documents") fDocuments(main);
  else fAdaptation(main);
  layout.append(main);
  const status = elem("footer", null, "fw-footer"),
    message = uiEl("span", flow.status || "Ready");
  message.id = "fw-status";
  message.setAttribute("role", "status");
  const stop = fButton("Stop", () => send("cancel"));
  stop.id = "fw-stop";
  stop.disabled = !state.busy;
  const navigation = fRow();
  if (project && stepIndex > 0)
    navigation.append(fButton("← Back", () => fStep(steps[stepIndex - 1][0])));
  if (project && stepIndex < steps.length - 1)
    navigation.append(
      fButton(`${steps[stepIndex + 1][1]} →`, () =>
        fStep(steps[stepIndex + 1][0]),
      ),
    );
  status.append(message, stop, navigation);
  const monitor = elem("section", null, "fw-training-monitor");
  monitor.id = "fw-training-monitor";
  root.append(tabs, rail, monitor, layout, status);
  fRenderTrainingMonitor();
  fUpdateButtons();
  if (
    flow.kind === "documents" &&
    project?.documents.length &&
    !flow.page &&
    flow.pageRequested !== project.documents[0].sha256
  ) {
    flow.pageRequested = project.documents[0].sha256;
    send("knowledge_page", { sha256: flow.pageRequested, page: 1 });
  }
};
function fReportState(report) {
  if (report.metric_version !== "adaptml-contract-v2")
    return "Recheck required";
  const version = report.rows?.some((r) => r.adapter) ? "adapter" : "base";
  const rows = report.rows || [];
  if (rows.some((r) => r[version]?.pass == null)) return "Review required";
  return rows.length && rows.every((r) => r[version]?.pass === true)
    ? "Checks passed"
    : "Checks failed";
}
function fVersions() {
  const t = fTask(),
    a = flow.kind === "documents" ? flow.project.adapter : t.adapter;
  const s = wfSelect(
    [["base", "Base model"], ...(a ? [["adapter", "Adapted model"]] : [])],
    flow.adapted[flow.kind] ? "adapter" : "base",
  );
  if (!a) flow.adapted[flow.kind] = false;
  s.onchange = () => (flow.adapted[flow.kind] = s.value === "adapter");
  return fField("Model version", s);
}
function fAdaptation(main) {
  const task = fTask();
  if (flow.step === "setup") {
    const draft =
      flow.forms[flow.kind] ||
      (flow.forms[flow.kind] = {
        instructions: task.instructions,
        schema: JSON.stringify(task.schema, null, 2),
        format: task.format,
        contains: (task.rules?.contains || []).join("\n"),
        excludes: (task.rules?.excludes || []).join("\n"),
        max_chars: task.rules?.max_chars ?? "",
      });
    const instructions = fArea(draft.instructions, 4, "Task instructions");
    instructions.oninput = () => (draft.instructions = instructions.value);
    const box = fCard(
      "Model instructions",
      fField("Instructions supplied to the model", instructions),
    );
    const grid = elem("div", null, "fw-columns fw-setup");
    grid.append(box);
    if (flow.kind !== "behavior") {
      const schema = fArea(draft.schema, 11, "Output JSON Schema");
      schema.oninput = () => (draft.schema = schema.value);
      const format = wfSelect(
        [
          ["json", "Raw JSON"],
          ["tool_tag", "JSON inside <tool_call> tags"],
        ],
        draft.format,
      );
      format.onchange = () => (draft.format = format.value);
      box.append(
        fField("Model output framing", format),
        fNote(
          flow.kind === "tools"
            ? "Import a tools array or your output_schema. Tool execution belongs to your harness."
            : "Define the output fields and types. Use scenarios to check extracted values.",
        ),
      );
      const schemaBox = fCard(
        "Output schema",
        fRow(
          fButton("Import JSON…", () => {
            delete flow.forms[flow.kind];
            fSend("import_contract");
          }),
          fButton("Format JSON", () => {
            try {
              draft.schema = JSON.stringify(JSON.parse(schema.value), null, 2);
              schema.value = draft.schema;
            } catch (e) {
              fError(e);
            }
          }),
        ),
        fField("Output JSON Schema", schema),
      );
      schemaBox.append(
        fDetails(
          "Supported schema keywords",
          fNote(
            "type (including nullable unions), properties, required, additionalProperties, items, enum, const, oneOf, anyOf, allOf, minimum, maximum, minLength, maxLength, minItems, maxItems. title, description and $schema are annotations. Other keywords, including $ref and pattern, are rejected.",
          ),
        ),
      );
      grid.append(schemaBox);
    } else {
      const contains = fArea(draft.contains, 3, "Required phrases"),
        excludes = fArea(draft.excludes, 3, "Forbidden phrases"),
        max = wfNumber(draft.max_chars, 1, 10000);
      contains.oninput = () => (draft.contains = contains.value);
      excludes.oninput = () => (draft.excludes = excludes.value);
      max.oninput = () => (draft.max_chars = max.value);
      grid.append(
        fCard(
          "Automatic checks",
          fField("Required phrases · one per line · case-sensitive", contains),
          fField("Forbidden phrases · one per line", excludes),
          fField("Maximum characters · optional", max),
          fNote("Human review decides whether a response meets the task."),
        ),
      );
    }
    const actions = fRow(
      fButton(
        flow.kind === "behavior"
          ? "Save response requirements"
          : "Save requirements",
        () => {
          try {
            const next = fClone(task);
            next.instructions = draft.instructions;
            next.format = flow.kind === "behavior" ? "text" : draft.format;
            if (flow.kind !== "behavior")
              next.schema = JSON.parse(draft.schema);
            next.rules = {
              contains: draft.contains.split("\n").filter(Boolean),
              excludes: draft.excludes.split("\n").filter(Boolean),
              max_chars: draft.max_chars ? Number(draft.max_chars) : null,
            };
            fSaveTask(next);
          } catch (e) {
            fError(e);
          }
        },
        true,
      ),
    );
    if (!task.cases.length && !task.history.length && !task.adapter)
      actions.append(
        fButton("Load starter example", () => {
          delete flow.forms[flow.kind];
          fSend("example");
        }),
      );
    actions.append(fNote("Save changes before running or training the model."));
    main.append(actions, grid);
  } else if (flow.step === "scenarios") fScenarios(main, task);
  else if (flow.step === "evaluate") {
    fEvaluation(main, task);
    fSection(
      main,
      "Try a request",
      (box) => fPlayground(box, task),
      flow.legacyStep === "playground",
    );
    fSection(main, "Save and export", fExport, flow.legacyStep === "export");
  } else if (flow.step === "train") fTraining(main, task);
  else fExport(main);
}
function fScenarios(main, task) {
  main.append(
    fRow(
      fButton("Add scenario", () => fCaseDialog(), true),
      fButton("Import JSON…", () => fSend("import_cases")),
      fButton("Edit scenario JSON", () => {
        const editor = fArea(
          JSON.stringify(task.cases, null, 2),
          18,
          "Scenario JSON",
        );
        showModal("Scenarios", [
          fNote(
            "JSON array: {input, expected, split, group}. Splits: train, validation, test. Keep related requests in the same group and split.",
          ),
          editor,
          fButton(
            "Validate and save",
            () => {
              try {
                const next = fClone(task);
                next.cases = JSON.parse(editor.value);
                fSaveTask(next);
              } catch (e) {
                fError(e);
              }
            },
            true,
          ),
        ]);
      }),
    ),
  );
  main.append(
    fDetails(
      "How to split scenarios",
      fNote(
        "Train examples teach the model. Validation guides iteration. Held-out tests measure acceptance. Import appends scenarios; duplicates and groups spanning splits are rejected.",
      ),
    ),
  );
  if (!task.cases.length) {
    main.append(
      fCard(
        "No scenarios yet",
        fNote(
          "Add a request and the expected response, or import a JSON scenario file.",
        ),
      ),
    );
    return;
  }
  const table = elem("table", null, "fw-table"),
    head = table.createTHead().insertRow();
  ["Request", "Expected result", "Split", ""].forEach((t) =>
    head.append(uiEl("th", t)),
  );
  task.cases.forEach((c, i) => {
    const r = table.insertRow();
    r.insertCell().textContent = c.input;
    r.insertCell().append(fRaw("Reference answer", c.expected));
    r.insertCell().append(fBadge(c.split));
    r.insertCell().append(
      fButton("Edit", () => fCaseDialog(i)),
      fButton("Remove", () => {
        const next = fClone(task);
        next.cases.splice(i, 1);
        fSaveTask(next);
      }),
    );
  });
  const wrap = elem("div", null, "fw-table-wrap");
  wrap.append(table);
  main.append(fCard("Scenarios · " + task.cases.length, wrap));
}
function fCaseDialog(
  index = null,
  input = "",
  expected = null,
  correction = false,
) {
  const task = fTask();
  let heldOut = false;
  if (correction && index === null) {
    const existing = task.cases.findIndex(
      (c) => c.input.trim().toLowerCase() === input.trim().toLowerCase(),
    );
    if (existing >= 0) {
      if (task.cases[existing].split === "train") index = existing;
      else {
        heldOut = true;
        input = "";
      }
    }
  }
  const c = index === null ? null : task.cases[index];
  const question = fArea(c?.input ?? input, 3, "Scenario request");
  const answer = fArea(
    correction && expected !== null
      ? expected
      : c
        ? typeof c.expected === "string"
          ? c.expected
          : JSON.stringify(c.expected, null, 2)
        : (expected ?? (flow.kind === "behavior" ? "" : "{}")),
    6,
    "Expected output",
  );
  const split = wfSelect(
      [
        ["train", "Train"],
        ["validation", "Validation"],
        ["test", "Held-out test"],
      ],
      c?.split || "train",
    ),
    group = wfText(c?.group || "", 100);
  if (heldOut) split.disabled = true;
  const notes = [];
  if (heldOut)
    notes.push(
      uiEl(
        "p",
        "This request belongs to validation or test. Enter a separate training request; the original check stays unchanged.",
        "fw-alert warning",
      ),
    );
  if (correction)
    notes.push(
      fNote(
        "After saving: open Fine-tuning, then Exam and export. Saving an example alone does not train the model.",
      ),
    );
  showModal(index === null ? "Add reviewed scenario" : "Edit scenario", [
    ...notes,
    fField("Request", question),
    fField(
      flow.kind === "behavior" ? "Reference answer" : "Expected JSON",
      answer,
    ),
    fField("Split", split),
    fField("Group · related prompts stay in one split", group),
    fButton(
      "Save scenario",
      () => {
        try {
          if (!question.value.trim())
            throw Error(
              uiT(
                "Enter a distinct training request and verify its expected answer.",
              ),
            );
          if (
            task.cases.some(
              (x, i) =>
                i !== index &&
                x.input.trim().toLowerCase() ===
                  question.value.trim().toLowerCase(),
            )
          )
            throw Error(
              uiT(
                "A scenario with this request already exists. Edit it in Scenarios or use a distinct request.",
              ),
            );
          const next = fClone(task);
          const value = {
            input: question.value.trim(),
            expected:
              flow.kind === "behavior"
                ? answer.value
                : JSON.parse(answer.value),
            split: split.value,
            group: group.value,
          };
          if (index === null) next.cases.push(value);
          else next.cases[index] = value;
          fSaveTask(next);
        } catch (e) {
          fError(e);
        }
      },
      true,
    ),
  ]);
}
function fSuggestion(last) {
  if (last.suggestion) return last.suggestion;
  return null;
}
function fCorrection(last) {
  fCaseDialog(
    null,
    last.input,
    flow.kind === "behavior"
      ? (last.completion ?? last.raw)
      : JSON.stringify(fSuggestion(last) || last.parsed || {}, null, 2),
    true,
  );
}
function fDiagnostics(last) {
  const box = elem("section", null, "fw-diagnostics");
  box.append(uiEl("h3", "What to fix"));
  const renamed =
    last.parsed &&
    Object.hasOwn(last.parsed, "tool") &&
    !Object.hasOwn(last.parsed, "name") &&
    (last.diagnostics || []).some(
      (d) => d.path === "$.name" && d.code === "missing",
    );
  box.append(
    fNote(
      renamed
        ? "The contract expects name; the model returned tool. Rename the field to name."
        : last.format_ok
          ? "The JSON is readable, but its fields do not match the contract."
          : fTask().format === "tool_tag"
            ? "Return JSON inside the required <tool_call> tags."
            : "Return only valid JSON, without Markdown fences or surrounding prose.",
    ),
  );
  const list = elem("ul");
  for (const d of last.diagnostics || []) {
    if (["json", "framing"].includes(d.code)) continue;
    const row = elem("li"),
      path = elem("code", d.path);
    row.append(
      path,
      document.createTextNode(" — "),
      uiEl(
        "span",
        {
          missing: "Required field is missing",
          unexpected: "Field is not allowed",
          type: "Wrong value type",
          constant: "Value must equal",
          enum: "Allowed values",
          ambiguous_variant: "More than one schema alternative matches",
          constraint: "Value violates a schema constraint",
        }[d.code] || "Schema constraint failed",
      ),
    );
    if (["type", "constant", "enum"].includes(d.code))
      row.append(
        document.createTextNode(": "),
        elem("code", JSON.stringify(d.expected)),
      );
    list.append(row);
  }
  if (list.children.length) box.append(list);
  if (fSuggestion(last))
    box.append(
      fRaw(
        "Suggested correction · review before saving",
        fSuggestion(last),
        true,
      ),
      fNote(
        "This is a proposed training target, not a new model response. Check the tool and arguments yourself.",
      ),
    );
  else
    box.append(
      fNote(
        "No automatic correction is available. Compare the output with the contract and enter a reviewed reference answer.",
      ),
    );
  box.append(
    fRow(
      fButton("Review corrected example", () => fCorrection(last), true),
      fButton("Open contract", () => fStep("setup")),
    ),
    fDetails("Technical details", elem("pre", last.error || "")),
  );
  return box;
}
function fPlayground(main, task) {
  const request = fArea(fDraft(), 4, "Workflow request");
  request.oninput = () => (flow.drafts[flow.kind] = request.value);
  const run = () => {
    fRemember();
    fSend("run", { input: request.value, adapted: !!flow.adapted[flow.kind] });
  };
  const left = fCard(
    "Request",
    fVersions(),
    request,
    fRow(
      fButton("Generate", run, true, true),
      fButton("Save as scenario", () => fCaseDialog(null, request.value)),
    ),
  );
  const right = fCard("Model output");
  const last = task.history.at(-1);
  if (last) {
    const checks = fRow(fBadge(last.adapted ? "Adapted model" : "Base model"));
    if (flow.kind === "behavior") checks.append(fBadge("Review required"));
    else {
      checks.append(fBadge(last.format_ok ? "Format valid" : "Format invalid"));
      if (last.format_ok)
        checks.append(
          fBadge(last.schema_ok ? "Schema valid" : "Schema mismatch"),
        );
    }
    right.append(checks, fRaw("Raw model output · unchanged", last.raw, true));
    if (last.error) right.append(fDiagnostics(last));
    right.append(
      fRaw("Parsed result and checks", last),
      fRow(
        fButton("Correct / add to training", () => fCorrection(last)),
        fInspect("Inspect in Explorer"),
      ),
    );
  } else {
    right.classList.add("fw-output-empty");
    right.append(
      fNote("No response yet"),
      fNote(
        "Enter a request and select Generate. The original model output and validation checks appear here.",
      ),
    );
  }
  const grid = elem("div", null, "fw-columns fw-playground");
  grid.append(left, right);
  main.append(
    grid,
    fDetails(
      "Generation settings",
      fNote(
        "Greedy decoding · 512 input tokens · up to 128 output tokens. Oversized contracts are rejected explicitly.",
      ),
    ),
  );
  if (task.history.length > 1)
    main.append(fRaw("Earlier requests", task.history.slice(0, -1)));
}
function fEvaluation(main, task, initialSplit = flow.split) {
  const split = wfSelect(
    [
      ["validation", "Validation"],
      ["test", "Held-out test"],
    ],
    initialSplit,
  );
  split.onchange = () => (flow.split = split.value);
  const evaluate = fButton(
    task.adapter ? "Compare base / adapter" : "Run baseline",
    () => fSend("evaluate", { split: split.value }),
    true,
    true,
  );
  const checkSplit = () => {
    evaluate.dataset.unavailable = String(
      !task.cases.some((c) => c.split === split.value),
    );
    evaluate.title =
      evaluate.dataset.unavailable === "true"
        ? "Add scenarios in this split first."
        : "";
    fUpdateButtons();
  };
  split.onchange = () => {
    flow.split = split.value;
    checkSplit();
  };
  checkSplit();
  main.append(
    fRow(fField("Evaluation split", split), evaluate),
    fDetails(
      "Acceptance criteria",
      fNote(flowGoals[flow.kind]),
      fNote(
        "Every held-out scenario must pass. Both versions use identical requests and decoding settings. A small suite only supports claims about that suite.",
      ),
    ),
  );
  if (!task.reports.length) {
    main.append(
      fCard(
        "No evaluation yet",
        fNote("Add scenarios, then run a baseline before training."),
      ),
    );
    return;
  }
  task.reports
    .map((report, ri) => ({ report, ri }))
    .reverse()
    .forEach(({ report, ri }) => {
      const latest = ri === task.reports.length - 1;
      const section = elem("details", null, "fw-report");
      section.open = latest;
      section.append(
        uiEl(
          "summary",
          `Evaluation ${ri + 1} · ${report.split} · ${fReportState(report)}${report.revision !== task.revision || report.adapter !== (task.adapter?.fingerprint ?? null) ? " · previous configuration" : ""}`,
        ),
      );
      for (const version of ["base", "adapter"]) {
        const values = report.rows.map((r) => r[version]).filter(Boolean);
        if (!values.length) continue;
        const count = (k) => values.filter((r) => r[k] === true).length;
        const metrics = elem("div", null, "fw-metrics");
        for (const [label, value] of [
          [`${version} · passed`, `${count("pass")} / ${values.length}`],
          ["Format valid", `${count("format_ok")} / ${values.length}`],
          [
            flow.kind === "behavior" ? "Rules passed" : "Schema valid",
            `${count(flow.kind === "behavior" ? "rules_ok" : "schema_ok")} / ${values.length}`,
          ],
          [
            "Pending review",
            String(values.filter((r) => r.pass == null).length),
          ],
        ]) {
          const m = elem("div");
          m.append(elem("strong", value), uiEl("span", label));
          metrics.append(m);
        }
        section.append(metrics);
      }
      const cases = fDetails("Review cases");
      report.rows.forEach((row, i) => {
        const card = elem("details", null, "fw-case-result"),
          v = row.adapter || row.base;
        const label = elem("summary");
        label.append(
          fBadge(
            v.pass == null ? "Review required" : v.pass ? "Passed" : "Failed",
          ),
          elem("span", row.input),
        );
        card.append(label, fRaw("Expected", row.expected));
        const columns = elem("div", null, "fw-columns");
        for (const version of ["base", "adapter"]) {
          const value = row[version];
          if (!value) continue;
          const result = fCard(
            version === "base" ? "Base model" : "Adapted model",
            fRaw("Raw model output", value.raw, true),
            fRaw("Checks", value),
          );
          if (flow.kind === "behavior")
            result.append(
              fRow(
                fButton("Accept", () =>
                  fSend("review", {
                    report: ri,
                    row: i,
                    version,
                    accepted: true,
                  }),
                ),
                fButton("Reject", () =>
                  fSend("review", {
                    report: ri,
                    row: i,
                    version,
                    accepted: false,
                  }),
                ),
              ),
            );
          columns.append(result);
        }
        if (columns.children.length === 1) columns.classList.add("fw-single");
        card.append(columns);
        cases.append(card);
      });
      section.append(cases);
      main.append(section);
    });
}
function fTraining(main, task) {
  const documents = flow.kind === "documents",
    adapter = documents ? flow.project.adapter : task.adapter;
  const methods = {
    none: {
      label: "LoRA",
      note: "Train adapter matrices with the full-precision base model.",
    },
    nf4: {
      label: "QLoRA",
      note: "Train the same adapter matrices with frozen transformer weights stored in 4-bit NF4.",
    },
  };
  const scopes = {
    standard:
      "Adapt attention across all model blocks. Recommended for most tasks.",
    extended:
      "Adapt attention and MLP across all blocks. Requires more memory and careful evaluation.",
  };
  flow.trainingMethods ??= {};
  flow.trainingScopes ??= {};
  const method = elem("select");
  method.id = "training-method";
  for (const [key, preset] of Object.entries(methods)) {
    const option = uiEl("option", preset.label);
    option.value = key;
    method.append(option);
  }
  method.value = flow.trainingMethods[flow.kind] || "none";
  const scope = wfSelect(
    [
      ["standard", "Attention"],
      ["extended", "Attention + MLP"],
    ],
    flow.trainingScopes[flow.kind] || "standard",
  );
  scope.id = "training-target";
  const epochs = wfNumber(2, 1, 12),
    rank = wfNumber(4, 1, 8),
    rate = wfNumber(0.0003, 0.0001, 0.15, 0.0001),
    seed = wfNumber(42, 0, 4294967295),
    note = fNote(methods[method.value].note);
  method.onchange = () => {
    flow.trainingMethods[flow.kind] = method.value;
    uiLabel(note, methods[method.value].note);
  };
  scope.onchange = () => {
    flow.trainingScopes[flow.kind] = scope.value;
  };
  const train = fCard(
    "Supervised fine-tuning",
    fField("Training method", method),
    note,
    fDetails(
      "Training parameters",
      fField("Target modules", scope),
      fRow(
        fField("Epochs", epochs),
        fField("Rank", rank),
        fField("Learning rate", rate),
        fField("Seed", seed),
      ),
    ),
    fDetails(
      "Training limits",
      fNote(
        "Up to 48 train/validation examples, 512 total tokens and 128 answer tokens per example. GPU memory is checked before loading; training never silently falls back to another configuration.",
      ),
    ),
  );
  const action = fButton(
    "Train new adapter",
    () => {
      const config = {
        mode: scope.value,
        quantization: method.value,
        epochs: +epochs.value,
        rank: +rank.value,
        learning_rate: +rate.value,
        seed: +seed.value,
      };
      showModal("Train a new adapter", [
        fNote(methods[method.value].label + " · " + scopes[scope.value]),
        fNote(
          "Training uses only train examples; validation measures loss. Save AML first to retain the current adapter version. On success the active adapter for this task is replaced; evaluation history is retained.",
        ),
        fButton(
          "Start training",
          () => fStartTraining(config, documents),
          true,
          true,
        ),
      ]);
    },
    true,
    true,
  );
  const trainCount = documents
    ? flow.project.dataset?.counts?.[0] || 0
    : task.cases.filter((c) => c.split === "train").length;
  const testCount = documents
    ? flow.project.dataset?.counts?.[2] || 0
    : task.cases.filter((c) => c.split === "test").length;
  if (!trainCount || (!documents && !testCount)) {
    action.dataset.unavailable = "true";
    train.append(
      uiEl(
        "p",
        !trainCount
          ? "Add training examples before training an adapter."
          : "Add held-out test scenarios before training.",
        "fw-alert warning",
      ),
    );
  }
  train.append(action);
  if (adapter)
    train.append(
      fRaw("Training report · loss is not task acceptance", adapter.report),
    );
  const grid = elem("div", null, "fw-columns fw-training");
  grid.append(train);
  main.append(grid);
  if (
    !documents &&
    task.adapter_revision &&
    task.adapter_revision !== task.revision
  )
    main.append(
      fNote(
        "The contract or scenarios changed after training. Run evaluation again before accepting this adapter.",
      ),
    );
  grid.append(
    fCard(
      "Verify improvement",
      fNote(
        "Compare on validation while iterating. Use the held-out test split for acceptance. Training completion alone does not establish improved quality.",
      ),
      fButton("Go to evaluation →", () => fStep("evaluate")),
    ),
  );
  if (documents) {
    main.append(
      fDetails(
        "Validation before and after training",
        fNote(
          "Run validation before training to record the baseline, then repeat after training.",
        ),
        fButton(
          "Run validation",
          () => send("knowledge_evaluate", { split: "validation" }),
          false,
          true,
        ),
      ),
    );
  } else
    fSection(main, "Validation before and after training", (box) =>
      fEvaluation(box, task, "validation"),
    );
}
function fExport(main) {
  const grid = elem("div", null, "fw-columns");
  main.append(grid);
  grid.append(
    fCard(
      "Workflow package",
      fNote(
        "Save the project, contract or documents, scenarios, raw outputs and reports. Base weights are referenced by identity and are not copied.",
      ),
      fRow(
        fButton("Export package…", () => fSend("export"), true),
        fButton("Save AML…", () => send("save_runs", { prompt: prompt.value })),
      ),
    ),
  );
  const adapter =
    flow.kind === "documents" ? flow.project.adapter : fTask().adapter;
  const merged = fButton(
    "Export merged GGUF…",
    () => fSend("export_gguf"),
    false,
    true,
  );
  if (!adapter || !flow.project.gguf_ready) merged.dataset.unavailable = "true";
  grid.append(
    fCard(
      "Model artifact",
      fNote(
        "AdaptML adapters use a custom format. Merged GGUF includes every trained module and requires a verified base-model template.",
      ),
      merged,
      fNote(
        adapter
          ? flow.project.gguf_ready
            ? "Verified GGUF template available."
            : "This base model has no verified GGUF template."
          : "No trained adapter for this task.",
      ),
    ),
  );
  main.append(
    fDetails(
      "Reproduce the result",
      fNote(
        "Use the same base weights, chat template, contract, instructions and decoding settings. Exported raw runs include the exact prompt. AdaptML adapters are not standard PEFT files. Tool execution and external integration remain outside this workflow.",
      ),
    ),
  );
}
function fDocuments(main) {
  const project = flow.project;
  if (flow.step === "setup") {
    main.append(
      fCard(
        "Document task",
        fNote(project.goal || flowGoals.documents),
        fRow(fButton("Edit project", wfGoal, true)),
        fNote(
          "Answers use document sources. Missing information must be acknowledged.",
        ),
      ),
      fCard(
        "Sources and examples",
        fNote(
          "Documents supply retrieval context. Fine-tuning requires separate reviewed question-answer examples.",
        ),
        fButton("Prepare data →", () => fStep("scenarios")),
      ),
    );
  } else if (flow.step === "scenarios") {
    fLegacy(main, "documents");
    main.append(
      fCard(
        "Question set",
        fNote(
          project.dataset
            ? `${project.dataset.counts.join(" / ")} · ${["train", "validation", "test"].map(uiT).join(" / ")}`
            : "No dataset yet",
        ),
        fNote("Keep exam questions separate from training examples."),
        fRow(
          fButton(
            "Import JSONL…",
            () => send("knowledge_import_dataset"),
            true,
          ),
          fButton("Edit JSONL", () => send("knowledge_dataset")),
        ),
      ),
    );
    fSection(
      main,
      "Check source retrieval",
      (box) => fLegacy(box, "search"),
      flow.legacyStep === "search",
    );
  } else if (flow.step === "train") {
    fTraining(main, null);
    main.append(
      fNote("Retrieval can be evaluated without fine-tuning."),
      fButton("Continue without fine-tuning →", () => fStep("evaluate")),
    );
  } else {
    fLegacy(main, "evaluate");
    fSection(
      main,
      "Try a request",
      (box) => fLegacy(box, "chat"),
      flow.legacyStep === "chat",
    );
    fSection(main, "Save and export", fExport, flow.legacyStep === "export");
  }
}
function fDocumentContent(main) {
  const project = flow.project;
  if (flow.step === "documents") {
    const list = fCard(
      "Document library",
      fRow(
        fButton("Import document…", () => send("knowledge_import"), true),
        fButton("Edit project", wfGoal),
      ),
    );
    if (!project.documents.length)
      list.append(
        fNote(
          "Import a PDF or supported text document. Scanned PDFs require OCR before import.",
        ),
      );
    for (const doc of project.documents)
      list.append(
        fButton(`${doc.name} · ${uiCountPages(doc.pages)}`, () =>
          send("knowledge_page", { sha256: doc.sha256, page: 1 }),
        ),
      );
    list.append(
      fNote("Check extracted text and prepare question-answer examples below."),
    );
    main.append(list);
    fSection(main, "Preview source text", (box) => box.append(fPageCard()));
  } else if (flow.step === "search") {
    const request = fArea(fDraft(), 3, "Retrieval query");
    request.oninput = () => (flow.drafts.documents = request.value);
    main.append(
      fCard(
        "Search before generation",
        fNote(
          "BM25 lexical retrieval. Check whether the relevant passage is found before changing the model.",
        ),
        request,
        fRow(
          fButton(
            "Search",
            () => {
              fRemember();
              fSend("search", { question: request.value });
            },
            true,
          ),
          fButton("Retrieval settings", fRetrieval),
          fButton("Build / inspect index", () => send("knowledge_index")),
        ),
      ),
    );
    for (const s of flow.search)
      main.append(
        fCard(
          `${s.document} · ${uiT("Page")} ${s.page} · ${uiT("Score")} ${fixed(s.score, 2)}`,
          elem("pre", s.text, "fw-page-text"),
          fButton("Open source", () =>
            send("knowledge_page", { sha256: s.document_sha256, page: s.page }),
          ),
        ),
      );
    if (flow.page) main.append(fPageCard());
  } else if (flow.step === "chat") {
    const request = fArea(
      fDraft() || project.starter_question || "",
      3,
      "Document question",
    );
    request.oninput = () => (flow.drafts.documents = request.value);
    const chat = fCard("Ask the documents", fVersions());
    const history = project.workflows?.document_history || [];
    for (const turn of history) {
      chat.append(
        elem("p", turn.question, "fw-user"),
        elem("p", turn.answer.text, "fw-answer"),
      );
      if (!turn.answer.citations?.length)
        chat.append(
          fNote(
            "No citation in this response. Retrieved context is shown below for manual verification.",
          ),
        );
      for (const s of turn.answer.sources.filter((s) => s.included)) {
        chat.append(
          fButton(`[${s.ordinal}] ${s.document} · p. ${s.page}`, () =>
            send("knowledge_page", { sha256: s.document_sha256, page: s.page }),
          ),
        );
      }
    }
    chat.append(
      request,
      fRow(
        fButton(
          "Ask",
          () => {
            flow.drafts.documents = request.value;
            fSend("document_ask", {
              question: request.value,
              adapted: !!flow.adapted.documents,
            });
          },
          true,
          true,
        ),
        fInspect("Inspect latest run"),
      ),
    );
    if (history.length)
      chat.append(
        fRaw("Exact model input / raw answer", history.at(-1).answer),
      );
    chat.append(
      fDetails(
        "Conversation and retrieval settings",
        fNote(
          "Recent turns are included within the 512-token input budget. Retrieval uses the current question. Name the object explicitly if a follow-up retrieves the wrong passage.",
        ),
      ),
    );
    const grid = elem("div", null, "fw-columns");
    grid.append(chat, fPageCard());
    main.append(grid);
  } else if (flow.step === "evaluate") {
    const split = wfSelect(
      [
        ["validation", "Validation"],
        ["test", "Held-out test"],
      ],
      flow.split,
    );
    split.onchange = () => (flow.split = split.value);
    main.append(
      fCard(
        "Question set",
        fNote(
          project.dataset
            ? `${project.dataset.counts.join(" / ")} · ${["train", "validation", "test"].map(uiT).join(" / ")}`
            : "No dataset yet",
        ),
        fRow(
          fButton("Edit data", () => fStep("scenarios")),
          fField("Split", split),
          fButton(
            "Run evaluation",
            () => send("knowledge_evaluate", { split: flow.split }),
            true,
            true,
          ),
        ),
      ),
    );
    const report = project.report;
    if (report) {
      const table = elem("table", null, "fw-table fw-document-metrics"),
        h = table.createTHead().insertRow();
      [
        "Version",
        "Exact match",
        "Token F1",
        "Retrieval recall",
        "Citation precision",
      ].forEach((s) => h.append(uiEl("th", s)));
      for (const run of report.completed) {
        const m = run.metrics,
          r = table.insertRow();
        [
          uiT(methodNames[run.mode]),
          wfPercent(m.exact_match),
          wfPercent(m.token_f1),
          wfPercent(m.retrieval_recall),
          wfPercent(m.citation_precision),
        ].forEach((s) => (r.insertCell().textContent = s));
      }
      const wrap = elem("div", null, "fw-table-wrap");
      wrap.append(table);
      main.append(
        fCard(
          uiT("Evaluation") + " · " + uiT(report.split),
          wrap,
          fNote(
            "Exact match and token overlap are automatic proxies. Review factual support in the cited pages.",
          ),
        ),
      );
      for (const mode of report.completed) {
        const d = elem("details", null, "fw-report");
        d.append(uiEl("summary", methodNames[mode.mode]));
        for (const c of mode.cases)
          d.append(
            fCard(
              c.question,
              fNote(
                "Expected: " + (c.expected.join(" / ") || "No information"),
              ),
              elem("p", c.answer.text),
              fRaw("Sources and checks", c),
              fButton("Inspect comparison", () =>
                send("knowledge_compare", {
                  question: c.question,
                  mode: mode.mode,
                }),
              ),
            ),
          );
        main.append(d);
      }
    }
    if (project.inspect_ready)
      main.append(
        fButton("Open comparison in Explorer", () => send("knowledge_inspect")),
      );
  } else if (flow.step === "train") fTraining(main, null);
  else fExport(main);
}
function fPageCard() {
  const p = flow.page,
    card = fCard(
      p
        ? `${p.name} · ${uiT("Page")} ${p.page.number}/${p.count}`
        : "Source page",
    );
  if (p) {
    const prev = fButton("Previous", () =>
        send("knowledge_page", { sha256: p.sha256, page: p.page.number - 1 }),
      ),
      next = fButton("Next", () =>
        send("knowledge_page", { sha256: p.sha256, page: p.page.number + 1 }),
      );
    if (p.page.number <= 1) prev.dataset.unavailable = "true";
    if (p.page.number >= p.count) next.dataset.unavailable = "true";
    card.append(
      fRow(
        prev,
        next,
        fButton("Save original document…", () =>
          send("knowledge_original", { sha256: p.sha256 }),
        ),
      ),
      fNote("Extracted page text"),
      elem(
        "pre",
        p.page.text || "No extractable text on this page.",
        "fw-page-text",
      ),
    );
  } else {
    card.append(
      fNote("Select a document or a source reference to view its page here."),
    );
    for (const d of flow.project?.documents || [])
      card.append(
        fButton(d.name, () =>
          send("knowledge_page", { sha256: d.sha256, page: 1 }),
        ),
      );
  }
  return card;
}
window.workflowPage = (data) => {
  flow.page = data;
  renderWorkflows(flow.project);
};
function fRetrieval() {
  const c = flow.project.retrieval,
    chunk = wfNumber(c.chunk_words, 12, 160),
    overlap = wfNumber(c.overlap, 0, 159),
    top = wfNumber(c.top_k, 1, 12),
    budget = wfNumber(c.context_tokens, 80, 440),
    sentences = elem("input");
  sentences.type = "checkbox";
  sentences.checked = c.sentence_lines;
  showModal("Retrieval settings", [
    fField("Chunk size · words", chunk),
    fField("Overlap · words", overlap),
    fField("Top K", top),
    fField("Context budget · tokens", budget),
    fField("Split sentence lines", sentences),
    fButton(
      "Apply",
      () => {
        send("knowledge_retrieval", {
          settings: {
            chunk_words: +chunk.value,
            overlap: +overlap.value,
            top_k: +top.value,
            context_tokens: +budget.value,
            sentence_lines: sentences.checked,
          },
        });
        closeModal();
      },
      true,
    ),
  ]);
}
window.workflowEvent = (event, data) => {
  fTrainingEvent(event, data);
  if (event === "status") {
    flow.status = data.message;
    const s = $("fw-status");
    if (s) {
      uiLabel(s, data.message);
      s.title = data.message;
      s.classList.toggle("fw-error", !!data.error);
    }
    fUpdateButtons();
    if (flow.savingModal) {
      if (data.error) {
        fError(data.message);
        flow.savingModal = false;
      } else if (data.message === "Workflow saved") {
        flow.savingModal = false;
        if ($("modal").open) closeModal();
      }
    }
  }
  if (event === "workflow_search") {
    flow.search = data;
    renderWorkflows(flow.project);
  }
  if (event === "knowledge_progress" && data) {
    const s = $("fw-status");
    if (s) s.textContent = `${data.stage} · ${data.done}/${data.total}`;
  }
};
// Review an Explorer experiment explicitly; never change accepted workflow settings implicitly.
actions.push([
  "Review run in Workflow",
  null,
  () => {
    const run = state.view.runs[state.view.focus];
    if (!run) {
      showModal("No run selected", [
        fNote("Generate or select an Explorer run first."),
      ]);
      return;
    }
    workflowVisible(true);
    if (flow.kind === "documents") {
      flow.drafts.documents = run.prompt || prompt.value;
      fSend("document_state", {
        step: "chat",
        question: flow.drafts.documents,
      });
      return;
    }
    fCaseDialog(null, run.prompt || prompt.value, run.text || "");
  },
  {
    group: "comparison",
    reason: () =>
      !state.view.runs[state.view.focus]
        ? "Generate or select an Explorer run first."
        : null,
  },
]);
fRestoreTraining();
renderWorkflows(workflow.project);
function pythonRequest(operation) {
  const check = pythonFlow.stage === "check";
  const settings = {
    ...pythonFlow.settings,
    script_stage: check ? "check" : "train",
  };
  const source =
    operation === "project" || operation === "project_as"
      ? pythonFlow.trainingSource
      : pythonFlow.source;
  if (operation === "run") window.workspaceGuide?.start(settings);
  send("python_workflow", {
    operation,
    settings,
    source,
    project_name: pythonFlow.title,
    check_source: pythonFlow.checkSource || "",
  });
}
function pythonRefresh() {
  pythonFlow.refreshing = true;

  pythonButtons();
  pythonRequest("preview");
}
function pythonButtons() {
  if ($("wf-export-dataset"))
    $("wf-export-dataset").disabled =
      !pythonFlow.settings.dataset.trim() || state.busy || pythonFlow.running;
  if ($("wf-python-preview"))
    $("wf-python-preview").disabled = !pythonFlow.settings.dataset.trim();
  for (const key of [
    "run",
    "check",
    "save",
    "project",
    "validate",
    "evaluate",
    "export",
    "copy",
  ]) {
    const b = $("wf-python-" + key);
    if (b)
      b.disabled =
        state.busy ||
        pythonFlow.running ||
        pythonFlow.queued ||
        pythonFlow.refreshing ||
        !pythonFlow.source;
  }
  for (const tab of document.querySelectorAll(".py-stages button"))
    tab.disabled = state.busy || pythonFlow.running || pythonFlow.queued;
  if ($("wf-python-stop")) $("wf-python-stop").hidden = !pythonFlow.running;
}
function paintSource(text) {
  const target = $("wf-python-source");
  if (!target) return;
  const fragment = document.createDocumentFragment();
  const pattern =
    /(#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|class|if|elif|else|for|in|return|with|as|import|from|try|except|raise|True|False|None|while|and|or|not|yield)\b|\b\d+(?:\.\d+)?\b)/g;
  const lines = text.split("\n");
  lines.forEach((line, i) => {
    const row = elem("span", null, "py-line");
    row.dataset.line = i + 1;
    let pos = 0;
    for (const m of line.matchAll(pattern)) {
      row.append(document.createTextNode(line.slice(pos, m.index)));
      const token = m[0],
        type =
          token[0] === "#"
            ? "comment"
            : ['"', "'"].includes(token[0])
              ? "string"
              : /^\d/.test(token)
                ? "number"
                : "keyword";
      row.append(elem("span", token, "py-" + type));
      pos = m.index + token.length;
    }
    row.append(document.createTextNode(line.slice(pos)));
    fragment.append(row);
    if (i < lines.length - 1) fragment.append(document.createTextNode("\n"));
  });
  target.replaceChildren(fragment);
}
function syncCodeFields() {
  const lines = pythonFlow.source.split("\n");
  const start = lines.indexOf("SETTINGS = {"),
    end = lines.indexOf("}", start + 1);
  const settings = lines.slice(start + 1, end);
  for (const key of Object.keys(pythonFlow.settings)) {
    const input = $("wf-python-" + key);
    if (!input || !input.matches("input,select")) continue;
    const prefix = '    "' + key + '": ';
    const generated = pythonFlow.baseline
      ?.split("\n")
      .find((l) => l.startsWith(prefix));
    const controlled =
      pythonFlow.manual != null &&
      (!generated || !settings.includes(generated));
    input.disabled = controlled;
    const label = input.closest(".py-field")?.querySelector("label");
    if (label) {
      label.classList.toggle("code-controlled", controlled);
      label.onclick = controlled
        ? () => {
            if (!pythonFlow.editing) $("wf-edit-code").click();
            const editor = $("wf-script-editor"),
              pos = editor.value.indexOf(prefix);
            editor.focus();
            editor.setSelectionRange(
              Math.max(0, pos),
              Math.max(0, pos) + prefix.length,
            );
          }
        : null;
    }
  }
}
function benchmarkValue(value) {
  if (value !== null && typeof value === "object") {
    const group = elem("dl", null, "benchmark-values");
    for (const [key, item] of Object.entries(value)) {
      const dd = elem("dd");
      dd.append(benchmarkValue(item));
      group.append(elem("dt", key), dd);
    }
    return group;
  }
  return elem("span", String(value ?? "—"));
}
function previewContent(data) {
  const body = [];
  for (const [index, row] of (data.rows || []).entries()) {
    if (data.indices) body.push(elem("strong", "#" + data.indices[index]));
    body.push(elem("pre", JSON.stringify(row, null, 2), "py-record"));
  }
  return body;
}
function displayPreview(data) {
  showModal("Dataset preview", previewContent(data));
}

let datasetPageRequest = 0,
  datasetBrowser;
function browseDataset(path, task) {
  const search = elem("input");
  search.type = "search";
  search.placeholder = uiT("Search all records");
  search.setAttribute("aria-label", search.placeholder);
  const items = elem("div", null, "dataset-records"),
    status = elem("span");
  status.setAttribute("role", "status");
  let page = 0,
    pages = 0,
    timer;
  const previous = button("Previous page", () => request(page - 1));
  const next = button("Next page", () => request(page + 1));
  function request(number) {
    clearTimeout(timer);
    if (!items.isConnected || !$("modal").open) return;
    page = Math.max(0, number);
    previous.disabled = next.disabled = true;
    items.replaceChildren();
    status.textContent = uiT("Reading dataset…");
    datasetBrowser.id = ++datasetPageRequest;
    send("dataset_preview", {
      path,
      task,
      id: datasetBrowser.id,
      page,
      query: search.value,
    });
  }
  const pager = fRow(previous, status, next);
  datasetBrowser = {
    id: 0,
    accept: (data) =>
      items.isConnected &&
      $("modal").open &&
      data.path === path &&
      data.id === datasetBrowser.id,
    render(data) {
      if (data.error) {
        status.textContent = uiT("Could not read the dataset.");
        items.replaceChildren(elem("p", data.error, "py-record"));
        return;
      }
      pages = Math.ceil(data.matches / data.size);
      if (page > 0 && page >= pages) {
        request(Math.max(0, pages - 1));
        return;
      }
      status.textContent =
        uiT("Records") +
        ": " +
        data.matches +
        " / " +
        data.total +
        (pages ? " · " + uiT("Page") + " " + (page + 1) + " / " + pages : "");
      items.replaceChildren(
        ...(data.rows.length
          ? previewContent(data)
          : [
              elem(
                "p",
                uiT(search.value ? "No matching records" : "Dataset is empty"),
              ),
            ]),
      );
      previous.disabled = page === 0;
      next.disabled = page + 1 >= pages;
      items.scrollTop = 0;
    },
  };
  search.oninput = () => {
    clearTimeout(timer);
    datasetBrowser.id = ++datasetPageRequest;
    previous.disabled = next.disabled = true;
    items.replaceChildren();
    status.textContent = uiT("Searching…");
    timer = setTimeout(() => request(0), 200);
  };
  showModal("Dataset browser", [search, pager, items]);
  request(0);
  search.focus();
}
function displayDatasetPath(path) {
  return path
    .replace(/^\\\\\?\\UNC\\/i, "\\\\")
    .replace(/^\\\\\?\\(?=[a-z]:\\)/i, "");
}
function requestCheckSample(infer = false) {
  const cfg = pythonFlow.settings;
  if (cfg.dataset)
    send("benchmark_sample", {
      path: cfg.dataset,
      index: cfg.case || 0,
      question: cfg.question,
      answer: cfg.answer,
      infer,
    });
}
function patchScript(manual, baseline, generated) {
  if (manual == null) return generated;
  const lines = manual.split("\n"),
    start = lines.indexOf("SETTINGS = {"),
    end = lines.indexOf("}", start + 1);
  const old = baseline.split("\n");
  if (start >= 0 && end > start)
    for (const line of generated.split("\n}")[0].split("\n")) {
      const match = line.match(/^    "([a-z_]+)": /);
      if (!match) continue;
      if (match[1] === "operation") {
        const at = lines.findIndex(
          (v, i) => i > start && i < end && v.startsWith(match[0]),
        );
        if (at >= 0) lines[at] = line;
        continue;
      }
      const previous = old.find((l) => l.startsWith(match[0]));
      const i = lines.indexOf(previous, start + 1);
      if (i > start && i < end) lines[i] = line;
    }
  return lines.join("\n");
}
let splitDialog = null;
let splitRequestId = 0;
function importDataset(path) {
  const panel = elem("section", null, "split-preview");
  const description = uiEl("p", "Reading dataset…");
  const controls = elem("div");
  const summary = elem("p");
  summary.setAttribute("aria-live", "polite");
  const hint = elem("p");
  const apply = button("Import dataset", () => request(true));
  const cancel = button("Cancel", closeModal);
  panel.append(description, controls, summary, hint, fRow(cancel, apply));
  const context = { panel, update };
  splitDialog = context;
  let group,
    digest,
    percentages = [80, 10, 10];
  showModal("Dataset split", [panel]);
  $("modal").addEventListener(
    "close",
    () => {
      if (splitDialog === context) splitDialog = null;
    },
    { once: true },
  );
  request(false);
  function request(commit) {
    apply.disabled = true;
    const id = ++splitRequestId;
    context.id = id;
    send("dataset_split", {
      path,
      task: pythonFlow.settings.task,
      id,
      options: { group, percentages, digest, apply: commit },
    });
  }
  function update(info) {
    if (info.dataset) {
      closeModal();
      pythonEvent("python_path", { field: "dataset", path: info.dataset });
      return;
    }
    if (!info.total) {
      description.textContent = uiT(info.problem);
      return;
    }
    digest = info.digest;
    group = info.group;
    description.textContent = info.complete
      ? uiT("This dataset already has a split. Import it as supplied.")
      : uiT(
          "Train fits the model. Validation compares recipes. Test measures final quality.",
        );
    if (!info.complete && !controls.childElementCount) {
      const label = uiEl("label", "Keep related records together");
      const select = elem("select");
      select.id = "wf-split-group";
      label.htmlFor = select.id;
      const each = uiEl("option", "Split individual rows");
      each.value = "";
      select.append(each);
      for (const field of info.fields) {
        const o = elem("option", field);
        o.value = field;
        select.append(o);
      }
      select.value = group;
      select.onchange = () => {
        group = select.value;
        request(false);
      };
      const ratios = fRow();
      for (const [index, name] of [
        "Train %",
        "Validation %",
        "Test %",
      ].entries()) {
        const caption = elem("label", name);
        const input = wfNumber(percentages[index], 0, 100);
        input.oninput = () => {
          percentages[index] = Number.isInteger(input.valueAsNumber)
            ? input.valueAsNumber
            : null;
          request(false);
        };
        caption.append(input);
        ratios.append(caption);
      }
      controls.append(
        label,
        select,
        uiEl(
          "p",
          "Choose the document, source or conversation ID if several rows share a source. Use individual rows for independent examples.",
        ),
        ratios,
      );
    }
    const counts = info.counts;
    summary.textContent =
      uiT("Records") +
      " · " +
      info.total +
      "   |   Train " +
      (counts.train || 0) +
      "   ·   Validation " +
      (counts.validation || 0) +
      "   ·   Test " +
      (counts.test || 0);
    const notes = [];
    if (!info.complete && group && info.groups != null)
      notes.push(
        group +
          " = " +
          info.sample +
          " · " +
          uiT("Distinct groups") +
          ": " +
          info.groups,
      );
    if (!info.complete && info.existing)
      notes.push(
        uiT("Previously assigned rows keep their split.") +
          " (" +
          info.existing +
          ")",
      );
    if (info.problem) notes.push(uiT(info.problem));
    else if ((counts.test || 0) < 10)
      notes.push(
        uiT(
          "The test set is small. A single answer can change the score substantially.",
        ),
      );
    hint.textContent = notes.join("\n");
    apply.disabled = !!info.problem;
  }
}
function paintRunProgress() {
  const row = $("wf-run-progress");
  if (!row) return;
  row.hidden = !workflowStarted;
  if (!workflowStarted) return;
  const seconds = Math.floor((Date.now() - workflowStarted) / 1000);
  const bar = row.querySelector("progress");
  if (workflowTotal > 0 && Number.isFinite(workflowDone)) {
    bar.max = workflowTotal;
    bar.value = workflowDone;
  } else bar.removeAttribute("value");
  row.querySelector("span").textContent =
    workflowStage +
    " · " +
    Math.floor(seconds / 60) +
    ":" +
    String(seconds % 60).padStart(2, "0");
}
function pythonEvent(event, data) {
  if (event === "python_dataset_preview") {
    if (datasetBrowser?.accept(data)) datasetBrowser.render(data);
    return;
  }
  if (event === "python_import") {
    importDataset(data.path);
    return;
  }
  if (event === "python_dataset_split") {
    if (
      splitDialog?.id === data.id &&
      splitDialog.panel.isConnected &&
      $("modal").open
    )
      splitDialog.update(data);
    return;
  }
  if (event === "python_benchmark_sample") {
    const cfg = pythonFlow.settings;
    if (cfg.dataset !== data.path || (cfg.case || 0) !== data.index) return;
    if (
      data.infer &&
      !pythonFlow.goalChosen &&
      cfg.task === "text" &&
      data.suggested
    ) {
      cfg.scenario = data.suggested;
      if ($("wf-python-scenario")) $("wf-python-scenario").value = cfg.scenario;
      pythonRefresh();
    }
    const sample = $("wf-check-sample");
    if (sample)
      sample.textContent =
        data.error ||
        [
          uiT("Test rows") + " · " + data.count,
          data.first
            ? JSON.stringify(data.first, null, 2)
            : uiT("No matching test row"),
        ].join("\n");
    return;
  }
  if (event === "python_project_new") {
    const examples = pythonFlow.examples;
    pythonFlow = freshPythonFlow();
    Object.assign(pythonFlow, {
      examples,
      title: data.name,
      projectActive: true,
      stage: "train",
    });
    Object.assign(pythonFlow.settings, {
      task: "text",
      model: state.model.path,
      scenario: "exact",
    });
    pythonFlow.settings.device =
      state.model.device || $("startup-device").value || "cpu";
    state.externalOutput = null;
    closeModal();
    showAdaptation();
    window.workspaceGuide?.refresh();
    return;
  }
  if (event === "python_project_saved") {
    pythonFlow.projectActive = true;
    pythonFlow.title = data.name;
    renderWorkflows(flow.project);
    return;
  }
  if (event === "python_example") {
    pythonFlow.projectActive = true;
    pythonFlow.goalChosen = false;
    pythonFlow.settings.case = 0;
    pythonFlow.settings.scenario =
      {
        "Document Chat": "document",
        "Tool Calling": "tool",
        "Structured Output": "json",
        "Response Behavior": "behavior",
      }[data.name] || "exact";
    pythonFlow.stage = "train";
    pythonFlow.checkDrafts = {};
    pythonFlow.loadedCheck = data.check || null;
    pythonFlow.loadedBase = data.baseline || "";
    pythonFlow.trainDraft = data.source || null;
    pythonFlow.trainBase = data.baseline || "";
    pythonFlow.editing = false;
    pythonFlow.queued = false;
    Object.assign(
      pythonFlow.settings,
      { max_example_tokens: 0 },
      data.settings || {},
      {
        model: data.model,
        dataset: data.dataset,
        output: data.output,
        task: "text",
        operation: "train",
      },
    );
    pythonFlow.settings.device =
      state.model.device || $("startup-device").value || "cpu";
    delete pythonFlow.settings.script_stage;
    pythonFlow.sample = data.first;
    pythonFlow.title = data.name;
    pythonFlow.log = [];
    showAdaptation();
    return;
  }
  if (event === "python_training_output") {
    const cfg = pythonFlow.settings;
    if (
      !pythonFlow.queued ||
      cfg.operation !== "train" ||
      cfg.output.trim() ||
      cfg.model !== data.settings.model ||
      cfg.dataset !== data.settings.dataset
    )
      return;
    cfg.output = data.path;
    if ($("wf-python-output")) $("wf-python-output").value = data.path;
    pythonRefresh();
    return;
  }
  if (event === "python_path") {
    pythonFlow.settings[data.field] = data.path;
    if (data.field === "dataset") {
      requestCheckSample(true);
      pythonFlow.sample = null;
      $("wf-first-record")?.remove();
    }
    if ($("wf-python-" + data.field))
      $("wf-python-" + data.field).value =
        data.field === "dataset" ? displayDatasetPath(data.path) : data.path;
    pythonRefresh();
  } else if (event === "python_preview") {
    if (
      Object.entries(pythonFlow.settings).some(
        ([k, v]) => v !== data.settings[k],
      )
    )
      return;
    if (
      data.settings.script_stage &&
      data.settings.script_stage !== (pythonFlow.stage || "train")
    )
      return;
    pythonFlow.refreshing = false;
    pythonFlow.trainingSource = patchScript(
      pythonFlow.trainDraft,
      pythonFlow.trainBase || "",
      data.source,
    );
    if (pythonFlow.trainDraft != null)
      pythonFlow.trainDraft = pythonFlow.trainingSource;
    pythonFlow.trainBase = data.source;
    pythonFlow.checkDrafts ??= {};
    const key = pythonFlow.settings.task + "/" + pythonFlow.settings.scenario;
    const draft = (pythonFlow.checkDrafts[key] ??= {
      text: pythonFlow.loadedCheck,
      base: pythonFlow.loadedBase || "",
    });
    pythonFlow.loadedCheck = null;
    pythonFlow.checkSource = patchScript(
      draft.text,
      draft.base,
      data.check || "",
    );
    if (draft.text != null) draft.text = pythonFlow.checkSource;
    draft.base = data.check || "";
    showGoalCriterion();
    const checking = pythonFlow.stage === "check";
    pythonFlow.baseline = checking ? draft.base : pythonFlow.trainBase;
    pythonFlow.manual = checking ? draft.text : pythonFlow.trainDraft;
    pythonFlow.source = checking
      ? pythonFlow.checkSource
      : pythonFlow.trainingSource;
    paintSource(pythonFlow.source);
    const input = $("wf-script-editor");
    if (input && input.value !== pythonFlow.source)
      input.value = pythonFlow.source;
    syncCodeFields();
    if (pythonFlow.queued) {
      if (
        pythonFlow.settings.operation === "train" &&
        !pythonFlow.settings.output.trim()
      )
        return;
      pythonFlow.queued = false;
      pythonFlow.running = true;
      pythonFlow.log = [];
      workflowStarted = Date.now();
      workflowDone = null;
      workflowTotal = null;
      workflowStage = uiT("Starting Python");
      clearInterval(workflowClock);
      workflowClock = setInterval(paintRunProgress, 1000);
      paintRunProgress();
      if ($("wf-python-fields")) $("wf-python-fields").disabled = true;
      if ($("wf-python-log")) $("wf-python-log").textContent = "";
      pythonRequest("run");
    }
  } else if (
    event === "python_line" ||
    (event === "status" && (pythonFlow.running || pythonFlow.queued))
  ) {
    let line = event === "status" ? data.message : data;
    if (event === "python_line") {
      try {
        const item = JSON.parse(line);
        if (item.dataset_stats) {
          const r = item.dataset_stats;
          const summary =
            uiT("Training tokens") +
            " · " +
            r.train_tokens +
            " · P95 " +
            (r.p95 ?? "—") +
            " · " +
            uiT("Maximum") +
            " " +
            (r.maximum ?? "—") +
            " / " +
            r.effective;
          const parts = [elem("strong", r.model), elem("p", summary)];
          const table = elem("table", null, "fw-table");
          const head = table.createTHead().insertRow();
          for (const label of [
            "Split",
            "Records",
            "Known document IDs",
            "Rows without document_id",
          ])
            head.append(uiEl("th", label));
          const body = table.createTBody();
          for (const split of ["train", "validation", "test"]) {
            const row = body.insertRow();
            for (const value of [
              split,
              r.counts[split],
              r.documents[split],
              r.missing_ids[split],
            ])
              row.insertCell().textContent = value;
          }
          parts.push(
            table,
            elem(
              "p",
              uiT("Model context") +
                " · " +
                (r.capacity ?? "—") +
                " · " +
                uiT("Configured token limit") +
                " · " +
                (r.limit || uiT("Model context")),
            ),
          );
          if (Object.values(r.missing_ids).some((n) => n > 0))
            parts.push(
              uiEl(
                "p",
                "Document overlap can only be checked for rows with document_id.",
              ),
            );
          if (r.overlaps.length)
            parts.push(
              elem(
                "p",
                uiT("Documents shared across splits") +
                  " · " +
                  r.overlaps.join(", "),
              ),
            );
          parts.push(
            elem(
              "p",
              uiT("Rows over the effective limit") + " · " + r.over.length,
            ),
          );
          if (r.over.length)
            parts.push(
              elem(
                "pre",
                r.over
                  .map(([n, tokens]) => "#" + n + " · " + tokens)
                  .join("\n"),
                "py-record",
              ),
            );
          if (r.skipped)
            parts.push(elem("p", uiT("Skipped rows") + " · " + r.skipped));
          showModal("Dataset validation", parts);
          line = summary;
        } else if (item.benchmark) {
          const result = item.benchmark;
          line = result.report;
          showModal("Benchmark", [
            ...Object.entries(result.summary).map(([name, value]) =>
              elem(
                "p",
                name +
                  " · " +
                  value.passed +
                  "/" +
                  value.scored +
                  " · " +
                  uiT("Human review") +
                  ": " +
                  value.review,
              ),
            ),
            elem("p", line),
            ...(result.cases || []).map((c) => {
              const box = elem("details", null, "benchmark-case");
              box.append(elem("summary", c.input), benchmarkValue(c));
              return box;
            }),
          ]);
        } else if (item.preview) {
          displayPreview(item.preview);
          line = uiT("Dataset preview");
        } else if (item.stage) {
          line = uiT(item.stage);
          if (item.side)
            line +=
              " · " +
              uiT(item.side === "base" ? "Base model" : "Adapter") +
              " #" +
              item.index;
          workflowDone = item.done;
          workflowTotal = item.total;
          if (item.total > 0 && Number.isFinite(item.done))
            line +=
              " · " +
              item.done +
              "/" +
              item.total +
              " (" +
              Math.floor((100 * item.done) / item.total) +
              "%)";
          workflowStage = line;
          paintRunProgress();
        }
      } catch {}
    }
    pythonFlow.log.push(line);
    if (pythonFlow.log.length > 500) pythonFlow.log.shift();
    const log = $("wf-python-log");
    if (log) {
      log.textContent = pythonFlow.log.join("\n");
      log.scrollTop = log.scrollHeight;
    }
    if (event === "status" && !data.busy) {
      clearInterval(workflowClock);
      workflowStarted = 0;
      paintRunProgress();
      pythonFlow.running = false;
      pythonFlow.queued = false;
      if ($("wf-python-fields")) $("wf-python-fields").disabled = false;
    }
  }
  pythonButtons();
}
function pythonPaneGrip(container, pane, vertical) {
  const grip = elem(
    "div",
    null,
    "splitter " + (vertical ? "vertical" : "horizontal"),
  );
  const dimension = vertical ? "width" : "height";
  const property = vertical ? "--py-sidebar-width" : "--py-log-height";
  const size = () => pane.getBoundingClientRect()[dimension];
  const maximum = () =>
    Math.floor(
      (vertical ? container.clientWidth : container.clientHeight) * 0.65,
    );
  const minimum = () => Math.min(vertical ? 180 : 32, maximum());
  grip.id = vertical ? "wf-python-divider" : "wf-python-log-divider";
  grip.tabIndex = 0;
  grip.setAttribute("role", "separator");
  grip.setAttribute("aria-orientation", vertical ? "vertical" : "horizontal");
  grip.setAttribute("aria-controls", pane.id);
  uiAttr(
    grip,
    "aria-label",
    vertical ? "Workflow settings width" : "Execution log height",
  );
  function resize(value) {
    const clamped = Math.round(Math.max(minimum(), Math.min(maximum(), value)));
    workspace.style.setProperty(property, clamped + "px");
    grip.setAttribute("aria-valuenow", clamped);
  }
  function sync() {
    grip.setAttribute("aria-valuemin", minimum());
    grip.setAttribute("aria-valuemax", maximum());
    grip.setAttribute("aria-valuenow", Math.round(size()));
  }
  grip.onfocus = sync;
  let start = 0,
    initial = 0;
  grip.onpointerdown = (e) => {
    if (e.button !== 0) return;
    start = vertical ? e.clientX : e.clientY;
    initial = size();
    sync();
    grip.setPointerCapture(e.pointerId);
    grip.classList.add("dragging");
    e.preventDefault();
  };
  grip.onpointermove = (e) => {
    if (grip.hasPointerCapture(e.pointerId))
      resize(initial + (vertical ? e.clientX - start : start - e.clientY));
  };
  grip.onlostpointercapture = () => {
    grip.classList.remove("dragging");
    persistLayout();
  };
  grip.onkeydown = (e) => {
    const step = e.shiftKey ? 32 : 8;
    const sizes = {
      Home: minimum(),
      End: maximum(),
      [vertical ? "ArrowLeft" : "ArrowDown"]: size() - step,
      [vertical ? "ArrowRight" : "ArrowUp"]: size() + step,
    };
    if (Object.hasOwn(sizes, e.key)) {
      e.preventDefault();
      resize(sizes[e.key]);
      persistLayout();
    }
  };
  requestAnimationFrame(sync);
  return grip;
}
function workflowTuningPresets() {
  const base = {
    rank: 8,
    epochs: 3,
    learning_rate: 0.0002,
    batch_size: 2,
    accumulation: 4,
    alpha: 16,
    dropout: 0.05,
    weight_decay: 0.01,
    schedule: "linear",
    warmup_ratio: 0.05,
    projections: "all",
    shuffle: true,
    seed: 42,
    clip: 1,
  };
  return [
    [
      "Quick run",
      {
        ...base,
        rank: 4,
        alpha: 4,
        epochs: 1,
        batch_size: 1,
        accumulation: 1,
        dropout: 0,
        weight_decay: 0,
        schedule: "constant",
      },
    ],
    ["Balanced", base],
    [
      "Low memory",
      { ...base, rank: 4, alpha: 8, batch_size: 1, projections: "v" },
    ],
  ];
}
function showGoalCriterion(target = $("wf-goal-criterion")) {
  if (!target) return;
  const cfg = pythonFlow.settings;
  const key = cfg.scenario || "exact";
  const criteria = {
    exact: "Return the reference answer exactly.",
    json: "Extract the requested data as JSON. Keys, values and their types must match the reference.",
    tool: "Choose the tool and arguments that produce the expected result and state in the local harness.",
    document:
      "Answer from the manual. The checker compares the duration and page when supplied, otherwise the full answer.",
    behavior:
      "Give a brief support reply with one clarifying question. The checker counts words and questions. A reviewer judges relevance.",
  };
  const draft = pythonFlow.checkDrafts?.[cfg.task + "/" + cfg.scenario];
  const custom = draft?.text != null && draft.text !== draft.base;
  uiLabel(
    target,
    custom
      ? "This project uses an edited check.py. Open Check quality to see the active scoring rule."
      : criteria[key],
  );
}
function renderPythonWorkflow(root) {
  const cfg = pythonFlow.settings;
  const checking = pythonFlow.stage === "check";
  const fields = elem("fieldset", null, "py-sidebar");
  fields.id = "wf-python-fields";
  fields.disabled = pythonFlow.running;
  const section = (title) => {
    const box = elem("section", null, "py-section");
    box.append(uiEl("h3", title));
    fields.append(box);
    return box;
  };
  function field(parent, key, label, input, browse = false) {
    input.id = "wf-python-" + key;
    const caption = uiEl("label", label);
    caption.htmlFor = input.id;
    input.oninput = () => {
      if (key === "dataset") {
        pythonFlow.sample = null;
        $("wf-first-record")?.remove();
      }
      cfg[key] =
        input.type === "checkbox"
          ? input.checked
          : input.type === "number"
            ? input.valueAsNumber
            : input.value;
      if (
        input.type === "number" &&
        (!input.checkValidity() || !Number.isFinite(cfg[key]))
      ) {
        pythonFlow.source = "";
        pythonButtons();
        return;
      }
      if (key === "scenario") {
        pythonFlow.goalChosen = true;
        showGoalCriterion();
      }
      if (
        checking &&
        ["case", "dataset", "question", "answer", "scenario"].includes(key)
      )
        requestCheckSample();
      pythonRefresh();
    };
    const row = elem("div", null, "py-input");
    row.append(input);
    if (browse)
      row.append(
        button(key === "dataset" ? "Import…" : "…", () =>
          send("python_path", { field: key, current: input.value }),
        ),
      );
    const block = elem("div", null, "py-field");
    if (input.type === "checkbox") {
      block.classList.add("py-toggle-field");
      caption.prepend(input);
      block.append(caption);
    } else block.append(caption, row);
    parent.append(block);
  }
  const action = (id, label, op, primary = false) => {
    const b = button(
      label,
      () => {
        if (state.busy || pythonFlow.running || pythonFlow.queued) return;
        cfg.operation = op;
        pythonFlow.queued = true;
        if (op === "train" && !cfg.output.trim()) {
          pythonButtons();
          pythonRequest("training_output");
        } else pythonRefresh();
      },
      primary ? "primary" : "",
    );
    b.id = "wf-python-" + id;
    return b;
  };
  const goal = section("Task objective");
  goal.id = "wf-task-goal";
  const select = elem("select");
  for (const [id, title] of [
    ["exact", "Exact answer"],
    ["document", "Document Chat"],
    ["json", "Structured Output"],
    ["tool", "Tool Calling"],
    ["behavior", "Response Behavior"],
  ]) {
    const option = uiEl("option", title);
    option.value = id;
    select.append(option);
  }
  cfg.scenario ??= "exact";
  select.value = cfg.scenario;
  field(goal, "scenario", "Goal", select);
  const criterion = elem("p", null, "fw-note");
  criterion.id = "wf-goal-criterion";
  goal.append(criterion);
  showGoalCriterion(criterion);
  const model = section("Model");
  model.append(
    elem("strong", state.model.name || cfg.model || "—", "py-model"),
    button("Switch model…", () => send("open_model")),
  );
  const data = section("Dataset");
  field(
    data,
    "dataset",
    "JSONL / ZIP / AML",
    wfText(displayDatasetPath(cfg.dataset), 4096),
    true,
  );
  const matchingExamples = pythonFlow.examples.filter(
    (item) => item.task === cfg.task,
  );
  const preview = button("Preview", () => browseDataset(cfg.dataset, cfg.task));
  preview.id = "wf-python-preview";
  const datasetActions = fRow(
    preview,
    action("validate", "Validate", "validate"),
    button("Create example…", () => {
      showModal(
        "Create example…",
        matchingExamples.map((item) =>
          button(item.name, () => {
            closeModal();
            send("example_dataset", { path: item.path });
          }),
        ),
      );
    }),
  );
  const exportDataset = button("Export dataset…", () =>
    send("export_dataset", { path: cfg.dataset, task: cfg.task }),
  );
  exportDataset.id = "wf-export-dataset";
  datasetActions.append(exportDataset);
  if (!checking) data.append(datasetActions);
  if (pythonFlow.sample) {
    const detail = elem("details");
    detail.id = "wf-first-record";
    detail.open = true;
    const values = elem("dl", null, "py-first");
    for (const [key, value] of Object.entries(pythonFlow.sample)) {
      values.append(
        elem("dt", key),
        elem("dd", typeof value === "string" ? value : JSON.stringify(value)),
      );
    }
    detail.append(uiEl("summary", "First record"), values);
    data.append(detail);
  }
  const nativeMessages = Array.isArray(pythonFlow.sample?.messages);
  if (nativeMessages)
    data.append(
      fNote(
        "Native messages detected. System, user and previous assistant messages form the context; loss applies only to the last assistant response.",
      ),
    );
  const columns = elem("div", null, "py-pair");
  field(columns, "question", "Question field", wfText(cfg.question, 256));
  field(columns, "answer", "Answer field", wfText(cfg.answer, 256));
  columns.hidden = nativeMessages;
  data.append(columns);
  if (!checking) {
    const limit = wfNumber(
      cfg.max_example_tokens ?? 0,
      0,
      Number.MAX_SAFE_INTEGER,
    );
    field(
      data,
      "max_example_tokens",
      "Maximum tokens per example (0 = model context)",
      limit,
    );
  }
  const check = elem("input");
  check.type = "checkbox";
  check.checked = cfg.skip_empty;
  check.onchange = () => {
    cfg.skip_empty = check.checked;
    pythonRefresh();
  };
  const label = elem("label", null, "py-check");
  label.append(check, uiEl("span", "Skip empty answers"));
  label.hidden = nativeMessages;
  data.append(label);
  const train = section("LoRA / QLoRA");
  cfg.quantization ??= "none";
  field(
    train,
    "quantization",
    "Training method",
    wfSelect(
      [
        ["none", "LoRA · full-precision base"],
        ["nf4", "QLoRA · 4-bit NF4 base"],
      ],
      cfg.quantization,
    ),
  );
  if (cfg.quantization === "nf4")
    train.append(
      fNote(
        "Frozen transformer weights use blocked 4-bit NF4 storage. Only LoRA matrices are trained; the exported adapter remains compatible with the original base.",
      ),
    );
  const pair = elem("div", null, "py-pair");
  field(pair, "rank", "Rank", wfNumber(cfg.rank, 1, 128));
  field(pair, "epochs", "Epochs", wfNumber(cfg.epochs, 1, 100));
  train.append(pair);
  field(
    train,
    "learning_rate",
    "Learning rate",
    wfNumber(cfg.learning_rate, 0.000001, 1, 0.000001),
  );
  const advanced = elem("details");
  advanced.append(uiEl("summary", "Advanced"));
  const opts = elem("div", null, "py-pair");
  const presets = elem("div", null, "py-presets");
  for (const [name, values] of workflowTuningPresets(cfg.task)) {
    presets.append(
      button(name, () => {
        if (pythonFlow.running || pythonFlow.queued || state.busy) return;
        for (const [key, value] of Object.entries(values)) {
          const control = $("wf-python-" + key);
          if (control.disabled) continue; // A custom Python expression owns this field.
          cfg[key] = value;
          if (control.type === "checkbox") control.checked = value;
          else control.value = String(value);
        }
        pythonRefresh();
      }),
    );
  }
  advanced.append(presets);
  for (const [key, label, initial, min, max, step] of [
    ["batch_size", "Examples per batch", 1, 1, 128, 1],
    ["accumulation", "Gradient accumulation", 1, 1, 128, 1],
    ["alpha", "LoRA alpha (0 = rank)", 0, 0, 1024, 1],
    ["dropout", "LoRA dropout", 0, 0, 0.95, 0.01],
    ["weight_decay", "Weight decay", 0, 0, 1, 0.001],
    ["warmup_ratio", "Warmup ratio", 0.05, 0, 0.5, 0.01],
  ]) {
    cfg[key] ??= initial;
    field(opts, key, label, wfNumber(cfg[key], min, max, step));
  }
  for (const [key, label, options] of [
    ["schedule", "Learning rate schedule", ["constant", "linear"]],
    ["projections", "Attention projections", ["all", "q", "v"]],
  ]) {
    cfg[key] ??= options[0];
    const select = elem("select");
    for (const value of options) {
      const o = elem("option", value);
      o.value = value;
      select.append(o);
    }
    select.value = cfg[key];
    field(opts, key, label, select);
  }
  cfg.shuffle ??= true;
  const shuffle = elem("input");
  shuffle.type = "checkbox";
  shuffle.checked = cfg.shuffle;
  field(opts, "shuffle", "Shuffle training rows", shuffle);

  field(opts, "seed", "Seed", wfNumber(cfg.seed, 0, 4294967295));
  field(opts, "clip", "Gradient clip", wfNumber(cfg.clip, 0.01, 100, 0.01));
  advanced.append(opts);
  train.append(advanced);
  const checks = section("Benchmark");
  cfg.case ??= 0;
  field(checks, "case", "Test number (0 = all)", wfNumber(cfg.case, 0, 10000));
  const sample = elem("p", null, "fw-note");
  sample.id = "wf-check-sample";
  checks.append(sample);
  checks.hidden = !checking;
  train.hidden = checking;
  if (checking) requestCheckSample();
  const output = section("Output");
  const outputPath = wfText(cfg.output, 4096);
  outputPath.placeholder = uiT("Created automatically when training starts");
  field(output, "output", "Adapter folder", outputPath, true);
  const inspectAdapter = button("Compare in Explorer", () =>
    window.adapterExplorer.open(),
  );
  inspectAdapter.id = "wf-adapter-compare";
  const exportAdapter = button("Export weights", () =>
    window.adapterExplorer.exportDialog(),
  );
  exportAdapter.id = "wf-python-export";
  output.append(
    fRow(
      button("Open adapter…", () => send("python_path", { field: "adapter" })),
      inspectAdapter,
      exportAdapter,
    ),
  );
  const examples = elem("details", null, "py-section");
  examples.append(uiEl("summary", "Workflow examples"));
  for (const item of matchingExamples)
    examples.append(
      button(item.name, () =>
        send("select_startup_project", { path: item.path }),
      ),
    );
  if (flow.project && state.research !== false)
    examples.append(
      button("Current AML project", () => {
        pythonFlow.open = false;
        renderWorkflows(flow.project);
      }),
    );
  fields.append(examples);
  const editor = elem("section", null, "py-editor"),
    bar = elem("header", null, "py-bar");
  const save = button("Export Python script…", () => pythonRequest("save"));
  save.id = "wf-python-save";
  const copy = button("Copy", async () => {
    try {
      await navigator.clipboard.writeText(pythonFlow.source);
    } catch {
      const t = elem("textarea");
      t.value = pythonFlow.source;
      document.body.append(t);
      t.select();
      document.execCommand("copy");
      t.remove();
    }
  });
  copy.id = "wf-python-copy";
  const source = elem("pre");
  source.id = "wf-python-source";
  const stop = button("Stop", () => send("cancel"));
  stop.id = "wf-python-stop";
  const project = button("Save AML…", () => pythonRequest("project"));
  project.id = "wf-python-project";
  const stages = elem("div", null, "py-stages");
  for (const [stage, label] of [
    ["train", "1 · Train"],
    ["check", "2 · Check quality"],
  ]) {
    const tab = button(label, () => {
      if (
        pythonFlow.running ||
        pythonFlow.queued ||
        stage === (pythonFlow.stage || "train")
      )
        return;
      pythonFlow.stage = stage;
      pythonFlow.editing = false;
      cfg.operation = stage === "check" ? "check" : "train";
      renderWorkflows(flow.project);
    });
    tab.dataset.stage = stage;
    tab.setAttribute(
      "aria-pressed",
      String((pythonFlow.stage || "train") === stage),
    );
    stages.append(tab);
  }
  bar.append(stages, elem("strong", checking ? "check.py" : "workflow.py"));
  if (checking) bar.append(action("check", "Check scenario", "check", true));
  else
    bar.append(
      action("run", "Train", "train", true),
      action("evaluate", "Evaluate", "evaluate"),
    );
  bar.append(stop, project, save, copy);
  const log = elem("pre", pythonFlow.log.join("\n"));
  log.id = "wf-python-log";
  const consoleBox = elem("section", null, "py-console");
  const heading = elem("div", null, "run-log-heading"),
    progress = elem("div");
  progress.id = "wf-run-progress";
  progress.hidden = !workflowStarted;
  progress.append(elem("progress"), elem("span"));
  heading.append(uiEl("strong", "Execution log"), progress);
  consoleBox.append(heading, log);
  consoleBox.id = "wf-python-console";
  const area = elem("textarea");
  area.id = "wf-script-editor";
  area.spellcheck = false;
  area.wrap = "off";
  area.value = pythonFlow.source;
  area.setAttribute("aria-label", checking ? "check.py" : "workflow.py");
  const codePane = elem("div", null, "py-code-pane");
  codePane.append(source, area);
  const syncScroll = () => {
    source.scrollTop = area.scrollTop;
    source.scrollLeft = area.scrollLeft;
  };
  area.onscroll = syncScroll;
  area.oninput = () => {
    paintSource(area.value);
    syncScroll();
    pythonFlow.source = area.value;
    pythonFlow.manual = area.value;
    if (checking) {
      pythonFlow.checkSource = area.value;
      pythonFlow.checkDrafts[cfg.task + "/" + cfg.scenario].text = area.value;
      showGoalCriterion();
    } else {
      pythonFlow.trainingSource = area.value;
      pythonFlow.trainDraft = area.value;
    }
    syncCodeFields();
    pythonButtons();
  };
  const edit = button("Edit Python", () => {
    pythonFlow.editing = !pythonFlow.editing;
    toggle();
    if (pythonFlow.editing) area.focus();
  });
  edit.id = "wf-edit-code";
  bar.append(edit);
  function toggle() {
    area.hidden = !pythonFlow.editing;
    codePane.classList.toggle("editing", !!pythonFlow.editing);
    source.setAttribute("aria-hidden", String(!!pythonFlow.editing));
    edit.setAttribute("aria-pressed", String(!!pythonFlow.editing));
    if (!pythonFlow.editing) paintSource(pythonFlow.source);
  }
  toggle();
  editor.append(
    bar,
    codePane,
    pythonPaneGrip(editor, consoleBox, false),
    consoleBox,
  );
  root.append(fields, pythonPaneGrip(root, fields, true), editor);
  if (workflow.open) pythonRefresh();
  else pythonButtons();
}
