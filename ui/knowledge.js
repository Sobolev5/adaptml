"use strict";

const defaultQuestion =
  "Какого цвета камешек лежал на лесной тропе в учебной версии?";
const workflow = {
  project: null,
  open: false,
  question: defaultQuestion,
  mode: "rag",
  split: "test",
  answer: null,
  progress: null,
  ready: false,
  homeText: "открой дверь",
  homeParsedText: null,
};
const methodNames = {
  base: "Base model",
  rag: "RAG",
  lora: "LoRA",
  hybrid: "LoRA + RAG",
};

function workflowVisible(open) {
  workflow.open = open;
  const tools = false;
  $("knowledge-pane").hidden = !open || tools;
  $("tool-studio").hidden = !open || !tools;
  $("knowledge-toggle").setAttribute("aria-expanded", String(open));
  $("workspace").classList.toggle("knowledge-open", open);
  document.body.classList.toggle("workflow-mode", open);
  syncPaneControls();
  if (open && tools) window.tsRender?.();
}
$("knowledge-toggle").onclick = () => showAdaptation();

function wfButton(label, action, { primary = false, compute = false } = {}) {
  const b = button(label, action, primary ? "primary" : "");
  if (compute) b.dataset.workflowCompute = "true";
  else b.dataset.workflowAction = "true";
  return b;
}
function wfUpdateButtons() {
  $("knowledge-pane")
    .querySelectorAll("[data-workflow-compute]")
    .forEach((b) => (b.disabled = state.busy || !workflow.ready));
  $("knowledge-pane")
    .querySelectorAll("[data-workflow-action]")
    .forEach((b) => (b.disabled = state.busy));
  $("knowledge-pane")
    .querySelectorAll("[data-unavailable]")
    .forEach((b) => (b.disabled = true));
}
function wfSection(title, settings = {}) {
  const details = elem("details", null, "workflow-step");
  details.open = settings.open !== false;
  details.append(elem("summary", title));
  const body = elem("div", null, "workflow-step-content");
  details.append(body);
  return [details, body];
}
function wfButtons(...buttons) {
  const row = elem("div", null, "workflow-buttons");
  row.append(...buttons);
  return row;
}
function wfLabel(caption, input) {
  const label = uiEl("label", caption, "workflow-field");
  label.append(input);
  return label;
}
function wfNumber(value, min, max, step = 1) {
  const x = elem("input");
  x.type = "number";
  x.value = value;
  x.min = min;
  x.max = max;
  x.step = step;
  return x;
}
function wfText(value, max) {
  const x = elem("input");
  x.type = "text";
  x.value = value;
  x.maxLength = max;
  return x;
}
function wfSelect(choices, active) {
  const select = elem("select");
  for (const [key, name] of choices) {
    const option = uiEl("option", name);
    option.value = key;
    select.add(option);
  }
  select.value = active;
  return select;
}
function wfExamples(open) {
  const examples = elem("div", null, "workflow-examples");
  for (const [name, description, id, action] of [
    [
      "Умный дом",
      "Команда, аргументы и пошаговый вызов Python в симуляторе.",
      "house",
      "home_template",
    ],
    [
      "Чат по инструкции",
      "Вопросы к PDF пылесоса, обучение LoRA и экспорт для LM Studio.",
      "manual",
      "vacuum_template",
    ],
  ]) {
    const b = wfButton("", () => open(action));
    b.classList.add("workflow-example");
    b.setAttribute("aria-label", name);
    const svg = icon(id);
    svg.setAttribute("aria-hidden", "true");
    const copy = elem("span");
    copy.append(elem("strong", name), elem("small", description));
    b.append(svg, copy);
    examples.append(b);
  }
  const [more, body] = wfSection("Другие примеры", { open: false });
  body.append(
    wfButtons(
      wfButton("Колобок", () => open("knowledge_template")),
      wfButton("Маршрутизация заявок", () => open("routing_template")),
    ),
  );
  return [examples, more];
}
function wfSave() {
  const save = wfButton("Сохранить .aml", () =>
    send("save_runs", { prompt: prompt.value }),
  );
  return wfButtons(
    save,
    wfButton("Переносимый .aml", () => send("knowledge_export")),
  );
}
function wfHome(project) {
  if (project.tool_studio) {
    const [section, body] = wfSection("Tool calling");
    body.append(
      elem(
        "p",
        "Choose functions, inspect model-selected calls and compare held-out tests.",
      ),
      wfButton(
        "Open Tool Studio",
        () => send("tool_studio", { operation: "open" }),
        { primary: true },
      ),
    );
    return section;
  }
  const [section, body] = wfSection("Симулятор Python");
  const phrase = wfText(workflow.homeText, 240);
  phrase.setAttribute("aria-label", "Команда умному дому");
  const preview = wfButton(
    "Разобрать команду",
    () => {
      workflow.homeParsedText = workflow.homeText;
      send("home_preview", { text: workflow.homeText });
    },
    { primary: true },
  );
  const execute = wfButton("Выполнить один вызов", () => send("home_execute"));
  const syncExecute = () => {
    const available =
      project.home_pending && workflow.homeText === workflow.homeParsedText;
    if (available) delete execute.dataset.unavailable;
    else execute.dataset.unavailable = "true";
    execute.disabled = !available || state.busy;
  };
  phrase.oninput = () => {
    workflow.homeText = phrase.value;
    syncExecute();
  };
  syncExecute();
  phrase.onkeydown = (e) => {
    if (e.key === "Enter" && !preview.disabled) preview.click();
  };
  const current = project.home;
  const indicators = elem("div", null, "home-indicators");
  for (const [name, value] of [
    ["Дверь", current.door_open ? "открыта" : "закрыта"],
    ["Кухня", current.lights.kitchen ? "свет включён" : "свет выключен"],
    ["Прихожая", current.lights.hall ? "свет включён" : "свет выключен"],
  ]) {
    const item = elem("div");
    item.append(elem("strong", name), elem("span", value));
    indicators.append(item);
  }
  const examples = wfButtons(
    ...["открой дверь", "выключи свет на кухне", "включи свет в прихожей"].map(
      (text) =>
        wfButton(text, () => {
          phrase.value = text;
          phrase.oninput();
          phrase.focus();
        }),
    ),
  );
  body.append(
    indicators,
    phrase,
    examples,
    wfButtons(
      preview,
      execute,
      wfButton("Сбросить состояние", () => send("home_reset")),
    ),
    elem(
      "small",
      project.home_pending
        ? "Разбор остановлен перед вызовом. Аргументы открыты в нижней панели."
        : "Команды обрабатывает учебный Python-симулятор.",
      "muted",
    ),
  );
  return section;
}
function wfHomeTrace(trace) {
  const dock = $("home-calls");
  dock.replaceChildren();
  if (!trace) {
    dock.append(
      elem("p", "Разберите команду, чтобы увидеть вызов Python.", "muted"),
    );
    return;
  }
  const call =
    trace.call.name +
    "(" +
    Object.entries(trace.call.args)
      .map(([key, value]) => key + "=" + JSON.stringify(value))
      .join(", ") +
    ")";
  const heading = elem(
    "strong",
    (trace.after ? "Вызов выполнен · " : "Перед вызовом · ") + call,
  );
  const columns = elem("div", null, "home-trace");
  for (const [label, value] of [
    ["Аргументы", trace.call.args],
    ["До", trace.before],
    ["После", trace.after],
  ]) {
    const column = elem("div");
    column.append(
      elem("small", label, "muted"),
      elem(
        "pre",
        value ? JSON.stringify(value, null, 2) : "Ожидает выполнения",
      ),
    );
    columns.append(column);
  }
  dock.append(heading, columns);
  openDock("home-calls");
}
function wfSummary(project) {
  if (window.renderWorkflows) {
    window.renderWorkflows(project);
    return;
  }
  const panel = $("knowledge-body");
  const sameProject = panel.dataset.project === project?.name;
  const scrollTop = sameProject ? panel.scrollTop : 0;
  const previous = new Map(
    sameProject
      ? [...panel.querySelectorAll(".workflow-step")].map((d) => [
          d.firstElementChild.textContent,
          d.open,
        ])
      : [],
  );
  const section = (title, open = true) =>
    wfSection(title, { open: previous.get(title) ?? open });
  panel.dataset.project = project?.name ?? "";
  panel.replaceChildren();
  if (!project) {
    panel.append(
      elem("h2", "Примеры"),
      ...wfExamples(send),
      wfButtons(
        wfButton("Новый проект", () => send("knowledge_new")),
        wfButton("Открыть .aml…", () => send("open_runs")),
      ),
    );
    wfUpdateButtons();
    return;
  }
  panel.append(
    elem("h2", project.name),
    elem("p", project.goal, "muted"),
    wfButtons(wfButton("Цель", wfGoal), wfButton("Другой пример…", wfTemplate)),
  );
  if (project.home) {
    panel.append(wfHome(project), wfSave());
    panel.scrollTop = scrollTop;
    wfUpdateButtons();
    return;
  }
  if (!workflow.ready || (project.manual_demo && !project.qwen_loaded))
    panel.append(
      elem(
        "p",
        project.manual_demo
          ? "Для русскоязычной инструкции используйте Qwen2.5 0.5B."
          : "Подключите модель проекта через меню Model.",
        "workflow-note",
      ),
      project.manual_demo
        ? wfButtons(
            wfButton("Открыть Qwen2.5 0.5B", () => send("open_qwen_model")),
          )
        : wfButtons(wfButton("Открыть модель…", () => send("open_model"))),
    );
  panel.append(elem("div", null, "workflow-progress"));
  const [data, dataBody] = section("1 · Источники и датасет");
  dataBody.append(
    wfButtons(
      wfButton("Импорт документа…", () => send("knowledge_import")),
      wfButton("Настроить поиск", wfRetrieval),
    ),
  );
  if (project.documents.length) {
    dataBody.append(
      ...project.documents.map((d) => {
        const b = wfButton(d.name + " · " + d.pages + " стр.", () =>
          send("knowledge_page", { sha256: d.sha256, page: 1 }),
        );
        b.classList.add("workflow-document");
        return b;
      }),
    );
    const [diagnostics, diagnosticBody] = wfSection("Диагностика поиска", {
      open: false,
    });
    diagnosticBody.append(
      wfButtons(
        wfButton("Проверить индекс BM25", () => send("knowledge_index")),
        elem(
          "small",
          project.index_chunks == null
            ? "Индекс строится при запросе"
            : project.index_chunks + " фрагментов",
          "muted",
        ),
      ),
    );
    dataBody.append(diagnostics);
  } else {
    dataBody.append(elem("small", "Источники проекта пока пусты.", "muted"));
  }
  dataBody.append(
    elem(
      "small",
      project.dataset
        ? project.dataset.counts.join(" / ") + " · train / validation / test"
        : "Датасет не добавлен",
      "muted",
    ),
    wfButtons(
      wfButton("Редактор JSONL", () => send("knowledge_dataset")),
      wfButton("Импорт JSONL", () => send("knowledge_import_dataset")),
    ),
  );
  const [compare, compareBody] = section("2 · Ответ и отладка");
  const hasDocuments = project.documents.length > 0;
  const area = elem("textarea");
  area.value = workflow.question;
  area.rows = 2;
  area.maxLength = 800;
  area.setAttribute(
    "aria-label",
    hasDocuments ? "Вопрос по документу" : "Промпт задачи",
  );
  area.oninput = () => (workflow.question = area.value);
  const modes = hasDocuments
    ? [
        ["rag", methodNames.rag],
        ["base", methodNames.base],
      ]
    : [["base", methodNames.base]];
  if (project.adapter) {
    modes.push(["lora", methodNames.lora]);
    if (hasDocuments) modes.push(["hybrid", methodNames.hybrid]);
  }
  if (!modes.some(([mode]) => mode === workflow.mode))
    workflow.mode = modes[0][0];
  const method = wfSelect(modes, workflow.mode);
  method.onchange = () => (workflow.mode = method.value);
  compareBody.append(
    area,
    wfButtons(
      method,
      wfButton(
        "Сравнить ответы",
        () => {
          if (workflow.question.trim())
            send("knowledge_compare", {
              question: workflow.question,
              mode: workflow.mode,
            });
        },
        { compute: true, primary: true },
      ),
    ),
  );
  if (workflow.answer) {
    const value = workflow.answer;
    compareBody.append(
      elem("small", value.question, "muted"),
      wfAnswer(
        "A · " +
          (value.a_mode === "rag" ? "Base model + RAG" : methodNames.base),
        value.a,
      ),
      wfAnswer("B · " + methodNames[value.mode], value.b),
    );
    if (value.mode === "hybrid")
      compareBody.append(
        elem(
          "small",
          "Одинаковый вопрос и фрагменты PDF для обоих ответов.",
          "muted",
        ),
      );
    if (project.manual_demo)
      compareBody.append(
        wfButton("Вход модели для LM Studio", () => {
          const input = elem("textarea", null, "lm-studio-prompt");
          input.readOnly = true;
          input.rows = 12;
          input.value = value.b.model_prompt;
          input.setAttribute("aria-label", "Текст для LM Studio");
          showModal("Вход модели для LM Studio", [
            elem(
              "p",
              "После загрузки GGUF вставьте этот текст в чат. В нём уже есть фрагменты PDF, использованные в AdaptML.",
            ),
            input,
            wfButton("Выделить текст", () => {
              input.focus();
              input.select();
            }),
          ]);
        }),
      );
  }
  if (project.inspect_ready)
    compareBody.append(
      wfButton("Открыть A/B в отладчике", () => send("knowledge_inspect"), {
        primary: true,
      }),
    );
  const [train, trainBody] = section(
    "3 · Обучение и оценка",
    !!project.report || !!project.adapter,
  );
  const split = wfSelect(
    [
      ["test", "Test"],
      ["validation", "Validation"],
      ["train", "Train"],
    ],
    workflow.split,
  );
  split.onchange = () => (workflow.split = split.value);
  trainBody.append(
    wfButtons(
      wfButton("Обучить LoRA", wfTrain, { compute: true }),
      wfButton("Импорт LoRA…", () => send("knowledge_import_adapter")),
    ),
  );
  if (project.adapter) {
    const m = project.adapter.report;
    trainBody.append(
      elem(
        "small",
        project.adapter.target +
          " · rank " +
          project.adapter.rank +
          " · " +
          project.adapter.parameters.toLocaleString() +
          " параметров",
        "muted",
      ),
    );
    if (m)
      trainBody.append(
        elem(
          "small",
          "Train loss " +
            fixed(m.initial_loss, 3) +
            " → " +
            fixed(m.final_loss, 3) +
            (m.validation_before === null
              ? ""
              : " · Validation " +
                fixed(m.validation_before, 3) +
                " → " +
                fixed(m.validation_after, 3)),
          "muted",
        ),
      );
  }
  trainBody.append(
    wfButtons(
      split,
      wfButton(
        "Оценить",
        () => send("knowledge_evaluate", { split: workflow.split }),
        { compute: true, primary: true },
      ),
    ),
  );
  if (project.report) {
    const overview = project.report.completed
      .map((m) => methodNames[m.mode] + " " + wfPercent(m.metrics.exact_match))
      .join(" · ");
    trainBody.append(
      elem("small", overview, "muted"),
      wfButton("Отчёт и рекомендации", wfReport),
    );
  }
  const [save, saveBody] = section("4 · Сохранение и экспорт");
  saveBody.append(wfSave());
  if (project.adapter)
    saveBody.append(
      wfButton("Экспорт LoRA", () => send("knowledge_export_adapter")),
    );
  const gguf = wfButton(
    "Экспорт GGUF для LM Studio",
    () => send("knowledge_export_gguf"),
    { primary: true, compute: true },
  );
  const ggufReason = !project.adapter
    ? "Сначала обучите или импортируйте LoRA."
    : !project.available
      ? "Откройте базовую модель этого проекта."
      : !project.gguf_ready
        ? "Для открытой модели требуется проверенный базовый GGUF."
        : null;
  if (ggufReason) {
    gguf.dataset.unavailable = "true";
    gguf.title = ggufReason;
  }
  saveBody.append(gguf);
  if (ggufReason) saveBody.append(elem("small", ggufReason, "muted"));
  panel.append(data, compare, train, save);
  panel.scrollTop = scrollTop;
  wfProgress();
  wfUpdateButtons();
}

function wfAnswer(title, a) {
  const block = elem("div", null, "workflow-answer");
  block.append(elem("strong", title), elem("div", a.text));
  const refs = a.sources.filter(
    (s) => s.included && a.citations.includes(s.ordinal),
  );
  const chosen = refs.length ? refs : a.sources.filter((s) => s.included);
  if (chosen.length) {
    block.append(
      elem(
        "small",
        refs.length ? "Цитаты из ответа" : "Контекст передан модели",
        "muted",
      ),
    );
    for (const src of chosen) {
      const citation = wfButton(
        "[" + src.ordinal + "] " + src.document + " · " + src.page,
        () =>
          send("knowledge_page", {
            sha256: src.document_sha256,
            page: src.page,
          }),
      );
      citation.classList.add("workflow-citation");
      citation.title = src.text;
      block.append(citation);
    }
  }
  if (a.sources.length) {
    const details = elem("details");
    details.append(elem("summary", "Результаты BM25"));
    for (const item of a.sources) {
      const line = elem(
        "div",
        item.document +
          " · стр. " +
          item.page +
          " · " +
          fixed(item.score, 2) +
          " · " +
          (item.included ? "во входе" : "за бюджетом"),
        "muted",
      );
      line.title = item.text;
      details.append(line);
    }
    block.append(details);
  }
  return block;
}
function wfPercent(v) {
  return Number.isFinite(v) ? (v * 100).toFixed(0) + "%" : "—";
}
function wfProgress() {
  const target = $("knowledge-body").querySelector(".workflow-progress");
  if (!target) return;
  target.replaceChildren();
  if (!workflow.progress) return;
  const { stage, done, total } = workflow.progress;
  const meter = elem("progress");
  meter.value = done;
  meter.max = total;
  target.append(
    elem("small", stage + " · " + done + "/" + total),
    meter,
    button("Отменить", () => send("cancel")),
  );
}
function wfGoal() {
  const project = workflow.project;
  const name = wfText(project.name, 90),
    goal = elem("textarea");
  goal.rows = 3;
  goal.value = project.goal;
  goal.maxLength = 1000;
  showModal("Project requirements", [
    wfLabel("Name", name),
    wfLabel("Desired outcome", goal),
    wfButton(
      "Save",
      () => {
        send("knowledge_goal", { name: name.value, goal: goal.value });
        closeModal();
      },
      { primary: true },
    ),
  ]);
}
function wfTemplate() {
  showModal("Примеры Workflow", [
    elem("p", "Пример заменит текущую задачу в Workflow."),
    wfButtons(
      wfButton("Сохранить текущий .aml", () => {
        closeModal();
        send("save_runs", { prompt: prompt.value });
      }),
    ),
    ...wfExamples((action) => {
      workflow.answer = null;
      send(action);
      closeModal();
    }),
  ]);
}
function wfRetrieval() {
  const config = workflow.project.retrieval;
  const chunk = wfNumber(config.chunk_words, 12, 160),
    overlap = wfNumber(config.overlap, 0, 159),
    top = wfNumber(config.top_k, 1, 12),
    budget = wfNumber(config.context_tokens, 80, 440);
  const sentences = elem("input");
  sentences.type = "checkbox";
  sentences.checked = !!config.sentence_lines;
  showModal("Поиск по документам", [
    elem(
      "p",
      "BM25 ищет фрагменты документа. Тексты найденных фрагментов подаются на вход модели в пределах заданного бюджета.",
    ),
    wfLabel("Размер фрагмента, слов", chunk),
    wfLabel("Перекрытие, слов", overlap),
    wfLabel("Количество кандидатов", top),
    wfLabel("Бюджет входа, токенов", budget),
    wfLabel(
      "Использовать отдельные предложения, если они идут по строкам",
      sentences,
    ),
    wfButton(
      "Применить",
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
      { primary: true },
    ),
  ]);
}
function wfTrain() {
  showAdaptation();
  fStep("train");
}

function wfReport() {
  const report = workflow.project.report;
  if (!report) return;
  const table = elem("table"),
    head = table.createTHead().insertRow();
  for (const title of [
    "Режим",
    "Exact",
    "F1",
    "Recall@k",
    "Цитаты P",
    "Нет ответа",
  ])
    head.append(elem("th", title));
  for (const mode of report.completed) {
    const m = mode.metrics,
      row = table.insertRow();
    for (const value of [
      methodNames[mode.mode],
      wfPercent(m.exact_match),
      wfPercent(m.token_f1),
      wfPercent(m.retrieval_recall),
      wfPercent(m.citation_precision),
      wfPercent(m.unanswerable_accuracy),
    ])
      row.insertCell().textContent = value;
  }
  const list = elem("ul", null, "workflow-advisor");
  for (const item of report.advisor) list.append(elem("li", item));
  const cases = elem("div", null, "workflow-cases");
  for (const mode of report.completed) {
    const details = elem("details");
    details.append(
      elem(
        "summary",
        methodNames[mode.mode] +
          " · " +
          mode.metrics.correct +
          "/" +
          mode.metrics.total,
      ),
    );
    for (const item of mode.cases) {
      const c = elem("article", null, "workflow-case");
      c.append(
        elem("strong", item.question),
        elem(
          "small",
          item.expected.length
            ? "Эталон: " + item.expected.join(" / ")
            : "Эталон: нет данных",
          "muted",
        ),
        elem("p", item.answer.text),
        wfButton(
          "Разобрать этот вопрос",
          () => {
            closeModal();
            workflow.question = item.question;
            workflow.mode = mode.mode;
            wfSummary(workflow.project);
            send("knowledge_compare", {
              question: item.question,
              mode: mode.mode,
            });
          },
          { compute: true },
        ),
      );
      details.append(c);
    }
    cases.append(details);
  }
  showModal("Оценка · " + report.split, [
    table,
    elem(
      "small",
      "Точное совпадение проверяет заданные варианты ответа. F1 измеряет совпадение слов.",
      "muted",
    ),
    list,
    cases,
  ]);
}
function wfPage(data) {
  if (window.workflowPage) {
    window.workflowPage(data);
    return;
  }
  const pre = elem(
    "pre",
    data.page.text || "На странице нет извлекаемого текста.",
    "workflow-page",
  );
  const open = (page) => send("knowledge_page", { sha256: data.sha256, page });
  const prev = wfButton("Назад", () => open(data.page.number - 1)),
    next = wfButton("Дальше", () => open(data.page.number + 1));
  prev.disabled = data.page.number <= 1;
  next.disabled = data.page.number >= data.count;
  showModal(data.name + " · " + data.page.number + "/" + data.count, [
    pre,
    wfButtons(
      prev,
      next,
      wfButton("Сохранить оригинал…", () =>
        send("knowledge_original", { sha256: data.sha256 }),
      ),
    ),
  ]);
}
function wfDataset(text) {
  const editor = elem("textarea");
  editor.rows = 15;
  editor.value = text;
  editor.spellcheck = false;
  editor.className = "script-source";
  showModal("Dataset · JSONL", [
    elem(
      "small",
      "Provide id, group, split, question and answers. Use page and document for source references. Keep each group in one split.",
      "muted",
    ),
    editor,
    wfButtons(
      wfButton(
        "Validate and save",
        () => {
          send("knowledge_set_dataset", { text: editor.value });
          closeModal();
        },
        { primary: true },
      ),
      wfButton("Export JSONL", () => send("knowledge_export_dataset")),
    ),
  ]);
}
window.knowledgeEvent = (event, data) => {
  switch (event) {
    case "status": {
      const ready =
        data.loaded &&
        (!workflow.project || workflow.project.available !== false);
      const changed = workflow.ready !== ready;
      workflow.ready = ready;
      if (changed) wfSummary(workflow.project);
      else wfUpdateButtons();
      break;
    }
    case "knowledge_open":
      workflowVisible(true);
      break;
    case "knowledge":
      if (!data || workflow.project?.name !== data.name) {
        workflow.answer = null;
        workflow.mode = data?.documents.length
          ? data.adapter
            ? "hybrid"
            : "rag"
          : data?.adapter
            ? "lora"
            : "base";
        workflow.question = data?.starter_question ?? defaultQuestion;
        workflow.homeText = "открой дверь";
        workflow.homeParsedText = null;
      } else if (data.adapter && !workflow.project?.adapter)
        workflow.mode = data.documents.length ? "hybrid" : "lora";
      workflow.project = data;
      $("home-tab").hidden = !data?.home;
      if (!data?.home && state.dock === "home-calls") openDock("output");
      workflow.ready = state.loaded && (!data || data.available !== false);
      wfSummary(data);
      if (workflow.open) workflowVisible(true);
      break;
    case "home_trace":
      wfHomeTrace(data);
      break;
    case "knowledge_answer":
      workflow.answer = data;
      wfSummary(workflow.project);
      break;
    case "knowledge_progress":
      workflow.progress = data;
      wfProgress();
      break;
    case "knowledge_page":
      wfPage(data);
      break;
    case "knowledge_dataset":
      wfDataset(data);
      break;
    case "knowledge_research":
      workflowVisible(false);
      pickTab("console");
      openDock("output");
      break;
  }
};
wfSummary(null);
