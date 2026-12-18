// Contextual help stays local. Only completed script operations advance the guide.
window.workspaceGuide = (() => {
  const panel = $("workspace-guide"),
    toggle = $("guide-toggle"),
    action = $("guide-action");
  const tr = (en, ru) => (uiLanguage === "ru" ? ru : en);
  let run,
    outcome = {},
    context = "",
    pending = false,
    focusHelp = "",
    sampledTensor = "";
  let previousStep = "";
  let expanded = true;
  try {
    expanded = localStorage.getItem("adaptml-guide-expanded") !== "no";
  } catch {}
  const identity = (cfg) =>
    JSON.stringify([
      cfg.model,
      cfg.dataset,
      cfg.output,
      cfg.task,
      cfg.question,
      cfg.answer,
      cfg.skip_empty,
      cfg.max_example_tokens ?? 0,
    ]);
  const historyKey = "adaptml-guide-history-v1";
  let history = {},
    selectedStep = "",
    receiptKey = "",
    receiptTimer,
    diskStamp = null;
  try {
    history = JSON.parse(localStorage.getItem(historyKey) || "{}") || {};
  } catch {}
  function syncContext(cfg) {
    const key = identity(cfg);
    if (key !== context) {
      const previous = context && JSON.parse(context);
      const next = JSON.parse(key);
      const sameData =
        previous &&
        next.every((value, index) => index === 2 || value === previous[index]);
      const shared = {};
      if (sameData)
        for (const field of [
          "previewRows",
          "previewError",
          "validated",
          "counts",
        ]) {
          if (outcome[field] != null) shared[field] = outcome[field];
        }
      context = key;
      outcome = { ...history[key], ...shared };
      selectedStep = "";
      receiptKey = "";
      diskStamp = null;
    }
    if (!cfg.model || !cfg.output || receiptKey === key) return;
    receiptKey = key;
    clearTimeout(receiptTimer);
    receiptTimer = setTimeout(() => {
      if (context === key)
        send("adapter_receipt", {
          model: cfg.model,
          output: cfg.output,
          task: cfg.task,
        });
    }, 180);
  }
  function remember() {
    if (!context) return;
    delete history[context];
    history[context] = { ...outcome };
    for (const key of Object.keys(history).slice(0, -24)) delete history[key];
    try {
      localStorage.setItem(historyKey, JSON.stringify(history));
    } catch {}
  }
  function bodyHash(code) {
    // UI-controlled SETTINGS have their own scope; keep manual script edits detectable.
    const source = String(code || "");
    const body = source.replace(
      /^([\s\S]*?^SETTINGS = \{\r?\n)[\s\S]*?^\}/m,
      "$1}",
    );
    let h = 2166136261;
    for (let i = 0; i < body.length; i++)
      h = Math.imul(h ^ body.charCodeAt(i), 16777619);
    return h >>> 0;
  }
  function recipe(cfg) {
    const keys = [
      "scenario",
      "quantization",
      "rank",
      "epochs",
      "learning_rate",
      "batch_size",
      "accumulation",
      "alpha",
      "dropout",
      "weight_decay",
      "warmup_ratio",
      "schedule",
      "projections",
      "shuffle",
      "seed",
      "clip",
      "device",
    ];
    return JSON.stringify([
      keys.map((k) => cfg[k]),
      bodyHash(pythonFlow.trainingSource),
    ]);
  }
  const checkScope = (cfg) =>
    JSON.stringify([
      cfg.scenario,
      cfg.case || 0,
      bodyHash(pythonFlow.checkSource),
    ]);
  function start(cfg) {
    syncContext(cfg);
    selectedStep = "";
    run = {
      op: cfg.operation,
      key: context,
      recipe: recipe(cfg),
      scope: checkScope(cfg),
    };
    delete outcome.error;
    if (cfg.operation === "check") delete outcome.summary;
    if (cfg.operation === "evaluate") delete outcome.loss;
    refresh();
  }
  function onEvent(event, data) {
    if (event === "guide_adapter_receipt") {
      const c = pythonFlow.settings;
      if (
        context !== identity(c) ||
        data.model !== c.model ||
        data.output !== c.output ||
        data.task !== c.task ||
        run
      )
        return;
      if (!data.stamp || (outcome.stamp && outcome.stamp !== data.stamp)) {
        for (const k of [
          "saved",
          "opened",
          "loss",
          "summary",
          "exported",
          "trainedRecipe",
          "error",
        ])
          delete outcome[k];
      }
      diskStamp = data.stamp;
      outcome.stamp = data.stamp;
      remember();
      refresh();
      return;
    }
    if (
      event === "python_dataset_preview" &&
      datasetBrowser?.accept(data) &&
      data.path === pythonFlow.settings.dataset
    ) {
      syncContext(pythonFlow.settings);
      if (!data.error) {
        outcome.previewRows = data.total;
        delete outcome.previewError;
      } else outcome.previewError = data.error;
      remember();
      refresh();
    }
    if (event === "sample") sampledTensor = data.key || "";
    if (
      event === "python_example" ||
      event === "python_project_new" ||
      event === "model"
    ) {
      sampledTensor = "";
      outcome = {};
      context = "";
      run = null;
      focusHelp = "";
    }
    if (
      event === "adapter_result" &&
      context === identity(pythonFlow.settings)
    ) {
      if (data.exported) outcome.exported = data.exported;
      else if (data.modules) outcome.modules = data.modules.length;
      remember();
      refresh();
    }
    if (event === "python_path" && data.adapter) {
      syncContext({ ...pythonFlow.settings, output: data.path });
    }
    if (event === "python_line" && run) {
      let item;
      try {
        item = JSON.parse(data);
      } catch {
        if (/^[\w.]+(?:Error|Exception):/.test(String(data).trim()))
          run.errorDetail = String(data).trim();
        return;
      }
      if (item.dataset_stats) run.stats = item.dataset_stats;
      if (item.benchmark) {
        run.summary = item.benchmark.summary;
        run.report = item.benchmark.report;
      }
      const msg = String(item.stage || "");
      if (msg) {
        run.progress = msg;
        refresh();
      }
      if (msg.startsWith("Prepared ") || msg.startsWith("Validated ")) {
        const counts = Object.fromEntries(
          Array.from(msg.matchAll(/'(train|validation|test)': (\d+)/g), (m) => [
            m[1],
            Number(m[2]),
          ]),
        );
        if (counts.train != null && counts.test != null) run.counts = counts;
      }
      const loss =
        /Validation examples: (\d+), base loss: ([\d.eE+-]+), adapter loss: ([\d.eE+-]+)/.exec(
          msg,
        );
      if (loss)
        run.loss = {
          n: Number(loss[1]),
          base: Number(loss[2]),
          adapter: Number(loss[3]),
        };
      if (/^Saved (?:adapter: )?/.test(msg))
        run.saved = msg.replace(/^Saved (?:adapter: )?/, "");
      if (msg.startsWith("Exported ")) run.exported = msg.slice(9);
      if (msg.startsWith("Validated ")) run.validated = true;
      return;
    }
    if (
      event === "status" &&
      run &&
      !data.busy &&
      (data.error || data.message === "Python workflow completed")
    ) {
      if (run.key === identity(pythonFlow.settings)) {
        if (run.counts) outcome.counts = run.counts;
        if (run.stats) {
          outcome.tokenSummary = {
            train: run.stats.train_tokens,
            max: run.stats.maximum,
            limit: run.stats.effective,
          };
          outcome.validated = false;
        }
        if (data.error) {
          outcome.error = run.errorDetail || data.message;
          outcome.failedOp = run.op;
        } else if (run.op === "train" && run.saved) {
          outcome = {
            saved: run.saved,
            validated: outcome.validated,
            previewRows: outcome.previewRows,
            counts: outcome.counts,
            trainedRecipe: run.recipe,
          };
          receiptKey = "";
        } else if (run.op === "evaluate" && run.loss)
          Object.assign(outcome, { loss: run.loss });
        else if (run.op === "check" && run.summary) {
          outcome.summary = run.summary;
          outcome.scope = run.scope;
          outcome.report = run.report;
          delete outcome.checkChanged;
        } else if (run.op === "validate" && run.validated)
          outcome.validated = true;
        else if (run.op === "export" && run.exported)
          outcome.exported = run.exported;
        else outcome.last = run.op;
        remember();
      }
      run = null;
    }
    if (
      [
        "status",
        "model",
        "python_example",
        "python_preview",
        "python_path",
        "tokens",
        "view",
        "sample",
        "tab",
        "runtime_capabilities",
        "ui_language",
      ].includes(event)
    )
      refresh();
  }
  function refresh() {
    if (pending) return;
    pending = true;
    queueMicrotask(() => {
      pending = false;
      render();
    });
  }
  const checkTab = "[data-stage=check]",
    trainTab = "[data-stage=train]";
  function workflowStep() {
    const cfg = pythonFlow.settings,
      check = pythonFlow.stage === "check";
    syncContext(cfg);
    if (
      outcome.summary &&
      !pythonFlow.refreshing &&
      outcome.scope !== checkScope(cfg)
    ) {
      delete outcome.summary;
      outcome.checkChanged = true;
      remember();
    }
    const o = outcome;
    if (run?.progress) return [run.progress];
    if (run || pythonFlow.running || pythonFlow.queued)
      return [
        tr(
          "Python is running. Follow its progress in Execution log.",
          "Python выполняет скрипт. Ход работы виден в журнале выполнения.",
        ),
      ];
    if (
      !check &&
      (o.error?.includes("Evaluate requires validation rows") ||
        (o.saved && o.counts && !o.counts.validation))
    )
      return [
        tr(
          "This dataset has no validation split. You can still check the trained adapter on test.",
          "В датасете нет validation. Обученный адаптер можно проверить на test.",
        ),
        tr("Open quality check", "Открыть проверку"),
        checkTab,
      ];
    if (o.error && !o.error.includes("Evaluate requires validation rows"))
      return [
        tr(
          "The operation stopped. Read the error before retrying.",
          "Операция остановлена. Подробности приведены в журнале.",
        ),
        tr("Execution log", "К журналу"),
        "#wf-python-log",
        o.error,
      ];
    if (!cfg.dataset)
      return [
        tr(
          "Choose a dataset for this task.",
          "Выберите датасет для этой задачи.",
        ),
        tr("Import dataset", "Импортировать датасет"),
        "#wf-python-dataset + button",
      ];
    if (
      !check &&
      o.trainedRecipe &&
      !pythonFlow.refreshing &&
      o.trainedRecipe !== recipe(cfg)
    )
      return [
        tr(
          "Training settings changed. The saved adapter belongs to the previous recipe.",
          "Настройки обучения изменились. Сохранённый адаптер относится к прежнему рецепту.",
        ),
        tr("Choose a new output folder", "Выбрать новую папку"),
        "#wf-python-output + button",
      ];
    if (o.exported)
      return [
        tr("Weights exported to ", "Веса экспортированы в ") + o.exported,
      ];
    if (o.summary) {
      const { base, adapter } = o.summary;
      const score = (x) => (x.scored ? x.passed + "/" + x.scored : "—");
      if (adapter.passed < adapter.scored || adapter.review) {
        const failed = adapter.scored - adapter.passed;
        return [
          tr("Test · base ", "Test · база ") +
            score(base) +
            tr(" · adapter ", " · адаптер ") +
            score(adapter),
          tr("Review results", "Разобрать результат"),
          () => {
            expanded = true;
            selectedStep = "check";
            refresh();
          },
          tr("Failed: ", "Не прошли: ") +
            failed +
            tr(" · awaiting review: ", " · требуют ручной оценки: ") +
            (adapter.review || 0),
        ];
      }
      return [
        tr("Test · base ", "Test · база ") +
          score(base) +
          tr(" · adapter ", " · адаптер ") +
          score(adapter) +
          (adapter.review
            ? tr(" · manual review: ", " · вручную: ") + adapter.review
            : ""),
        check
          ? tr("Go to export", "Перейти к экспорту")
          : tr("Export weights", "Экспортировать веса"),
        check ? trainTab : "#wf-python-export",
        tr(
          "Compare both answers on each failed case in the report. Review unscored answers yourself. If the result suits your task, export the weights.",
          "В отчёте сравните оба ответа на каждом примере с ошибкой. Ответы без автоматической оценки просмотрите вручную. Если результат подходит для задачи, экспортируйте веса.",
        ),
      ];
    }
    if (check && o.counts?.test && !cfg.case && cfg.scenario !== "tool")
      return [
        tr("Ready to check ", "Можно проверить ") +
          o.counts.test +
          tr(
            " test examples against the task objective.",
            " примеров из test по цели задачи.",
          ),
        tr("Run check.py", "Запустить check.py"),
        "#wf-python-check",
      ];
    if (check)
      return [
        tr(
          "Check the goal on held-out examples from test.",
          "Оцените ответы модели на тестовой выборке.",
        ),
        tr("Run check.py", "Запустить check.py"),
        "#wf-python-check",
      ];
    if (o.loss) {
      const v = o.loss;
      return [
        tr("Validation · ", "Validation · ") +
          v.n +
          tr(" examples · loss ", " примеров · loss ") +
          v.base +
          " → " +
          v.adapter,
        tr("Check the task on test", "Проверить задачу на test"),
        checkTab,
        (v.adapter < v.base
          ? tr("Loss decreased.", "Ошибка снизилась.")
          : v.adapter > v.base
            ? tr(
                "Loss increased. Compare this recipe with your previous run on the same validation split.",
                "Ошибка выросла. Сравните рецепт с прошлым запуском на той же validation.",
              )
            : tr("Loss stayed the same.", "Ошибка осталась прежней.")) +
          " " +
          tr(
            "The next check scores actual outputs against your task objective.",
            "Следующий шаг покажет, сколько реальных ответов удовлетворяют цели задачи.",
          ),
      ];
    }
    if (o.saved || o.opened || diskStamp)
      return [
        o.opened || (!o.saved && diskStamp)
          ? tr(
              "Adapter folder selected. Evaluate it on this dataset.",
              "Выбрана папка адаптера. Проверьте его на этом датасете.",
            )
          : tr(
              "Adapter saved. Measure its validation loss.",
              "Адаптер сохранён. Теперь можно измерить ошибку на validation.",
            ),
        tr("Evaluate", "Оценить на validation"),
        "#wf-python-evaluate",
        o.saved,
      ];
    if (o.validated)
      return [
        tr(
          "Dataset validated. The adapter folder can be selected before training.",
          "Датасет проверен. Папка адаптера будет создана при запуске обучения, если в настройках не указан другой путь.",
        ),
        tr("Train adapter", "Обучить адаптер"),
        "#wf-python-run",
      ];
    if (o.previewError)
      return [
        tr("Could not read the dataset.", "Не удалось прочитать датасет."),
        tr("Preview dataset", "Посмотреть данные"),
        "#wf-python-preview",
      ];
    if (o.previewRows == null)
      return [
        tr(
          "Open a sample from the selected dataset.",
          "Посмотрите несколько записей выбранного датасета.",
        ),
        tr("Preview dataset", "Посмотреть данные"),
        "#wf-python-preview",
      ];
    return [
      tr("Records in dataset: ", "Записей в датасете: ") +
        o.previewRows +
        tr(
          ". Dataset validation is still pending.",
          ". Проверка датасета ещё не выполнялась.",
        ),
      tr("Validate dataset", "Проверить датасет"),
      "#wf-python-validate",
    ];
  }
  function explorerStep() {
    if (state.tab === "adapter-view") return [window.adapterExplorer?.hint()];
    if (state.tab === "tensors" && sampledTensor)
      return [
        tr("Inspecting ", "Выбран тензор ") +
          sampledTensor +
          tr(
            ". Values below show a sample of the stored base weights.",
            ". В таблице показана выборка значений базовых весов.",
          ),
      ];
    if (state.tab === "tensors")
      return [
        tr(
          "Select a tensor to see its shape, data type and a sample of values.",
          "Выберите тензор, чтобы увидеть его размерность, тип и примеры значений.",
        ),
        tr("Find a tensor", "Найти тензор"),
        "#tensor-filter",
      ];
    if (state.tab === "compare")
      return [
        tr(
          "Select two sets of weights in Diff to inspect their differences.",
          "Выберите два набора весов в Diff и сравните их различия.",
        ),
      ];
    if (state.research === false)
      return [
        tr(
          "Try a prompt to inspect the model output, or open Workflow to train on your examples.",
          "Введите промпт для просмотра ответа или откройте Workflow для обучения на своих примерах.",
        ),
        tr("Open Workflow", "Открыть Workflow"),
        "#knowledge-toggle",
      ];
    if (state.view.runs.some(Boolean))
      return [
        tr("Layer ", "Слой ") +
          state.view.layer +
          tr(
            " · select an output token and follow it across layers.",
            " · выберите токен ответа и проследите изменение его представления по слоям.",
          ),
        tr("Open Workflow", "Открыть Workflow"),
        "#knowledge-toggle",
      ];
    if (state.tokens.length && state.tokenPrompt === $("prompt").value)
      return [
        tr(
          "Tokens are ready. Run the base model to record its answer.",
          "Токены готовы. Запустите базовую модель, чтобы записать её ответ.",
        ),
        tr("Run Base", "Запустить базу"),
        "#run-a",
      ];
    return [
      tr(
        "Enter a prompt and see how the model divides it into tokens.",
        "Введите промпт и посмотрите, как модель делит текст на токены.",
      ),
      tr("Tokenize", "Токенизировать"),
      "#tokenize",
    ];
  }
  function progressRows(workflow) {
    const c = pythonFlow.settings,
      o = outcome;
    const none = tr("Not run", "Не запускалось"),
      done = tr("Done", "Готово");
    if (!workflow) {
      if (state.tab === "adapter-view")
        return [
          [
            "adapter",
            tr("Adapter comparison", "Сравнение адаптера"),
            window.adapterExplorer?.hint() || "",
            tr(
              "Click a point to inspect the module for that position.",
              "Выберите точку проекции для просмотра соответствующего модуля.",
            ),
          ],
        ];
      return [
        [
          "prompt",
          tr("Model", "Модель"),
          state.model.name || "—",
          tr(
            "The selected model supplies the weights for the current Explorer session.",
            "В Explorer используются веса этой модели.",
          ),
        ],
        [
          "tokens",
          tr("Input tokens", "Входные токены"),
          state.tokenPrompt === $("prompt").value && state.tokens.length
            ? String(state.tokens.length)
            : none,
          tr(
            "Tokens belong to the exact prompt in the editor. Editing it requires tokenizing again.",
            "Токены относятся к текущему тексту. После правки промпта нужна новая токенизация.",
          ),
        ],
        [
          "base",
          tr("Base run", "Базовый прогон"),
          state.view.runs[0] ? done : none,
          tr(
            "Run Base records outputs. Select a token to inspect its path through the layers.",
            "Run Base записывает ответ. Выберите токен для просмотра его пути по слоям.",
          ),
        ],
        [
          "sample",
          tr("Tensor inspected", "Просмотр тензора"),
          sampledTensor || "—",
          tr(
            "Open a tensor in the tree to read its stored values.",
            "Выберите тензор в дереве для просмотра значений.",
          ),
        ],
      ];
    }
    const counts = o.counts
      ? Object.entries(o.counts)
          .map(([k, v]) => k + " " + v)
          .join(" · ")
      : "";
    const score = o.summary?.adapter;
    const rows = [
      [
        "preview",
        tr("Dataset preview", "Просмотр данных"),
        o.previewError
          ? tr("Error", "Ошибка")
          : o.previewRows != null
            ? tr("Records: ", "Записей: ") + o.previewRows
            : tr("Not viewed", "Не просмотрено"),
        o.previewError ||
          tr(
            "Browse all records by page or search the dataset. It does not execute workflow.py.",
            "Доступны просмотр по страницам и поиск по всему датасету. Python-скрипт при этом не запускается.",
          ),
      ],
      [
        "validate",
        tr("Dataset validation", "Проверка данных"),
        o.validated ? counts || done : none,
        o.tokenSummary
          ? counts +
            " · " +
            tr("Training tokens: ", "Токенов train: ") +
            o.tokenSummary.train +
            " · " +
            tr("Maximum: ", "Максимум: ") +
            o.tokenSummary.max +
            " / " +
            o.tokenSummary.limit
          : counts ||
            tr(
              "Validate checks whether these records can be used by the training script.",
              "Проверка выясняет, сможет ли скрипт обучения обработать записи.",
            ),
      ],
      [
        "train",
        tr("Training", "Обучение"),
        o.saved
          ? o.trainedRecipe !== recipe(c)
            ? tr("Recipe changed", "Рецепт изменён")
            : done
          : diskStamp
            ? tr("Existing adapter found", "Найден сохранённый адаптер")
            : none,
        o.saved ||
          (diskStamp
            ? c.output
            : tr(
                "Train writes new weights to the output folder. Opening a dataset does not train a model.",
                "Train запишет новые веса в папку результата. Открытие датасета ещё не означает, что модель обучена.",
              )),
      ],
      [
        "evaluate",
        tr("Validation loss", "Ошибка на validation"),
        o.loss ? o.loss.base + " → " + o.loss.adapter : none,
        o.loss
          ? tr("Compared on ", "Сравнение на ") +
            o.loss.n +
            tr(" validation examples.", " примерах validation.")
          : tr(
              "Evaluate compares base and adapter on the validation split. You can proceed to test without it.",
              "Evaluate сравнивает базу и адаптер на validation. Этот шаг можно пропустить и перейти к test.",
            ),
      ],
      [
        "check",
        tr("Task on test", "Цель на test"),
        score
          ? score.passed +
            "/" +
            score.scored +
            (score.review
              ? " · " + tr("review ", "вручную ") + score.review
              : "")
          : o.checkChanged
            ? tr("Check changed", "Условия проверки изменились")
            : none,
        score
          ? tr("Base score: ", "База: ") +
            o.summary.base.passed +
            "/" +
            o.summary.base.scored +
            (o.report ? " · " + o.report : "")
          : tr(
              "Run check.py to score actual predictions for the current scenario.",
              "Запустите check.py для оценки ответов по текущему сценарию.",
            ),
      ],
      [
        "export",
        tr("Export", "Экспорт"),
        o.exported ? done : none,
        o.exported ||
          tr(
            "Export is optional. The adapter can already be used from its training folder.",
            "Экспорт по желанию. Готовый адаптер можно использовать из папки обучения.",
          ),
      ],
    ];
    for (const row of rows) {
      if (run?.op === row[0]) {
        row[2] = tr("Running", "Выполняется");
        row[3] = run.progress || row[3];
      } else if (o.error && o.failedOp === row[0]) {
        row[2] = tr("Error", "Ошибка");
        row[3] = o.error;
      }
    }
    return rows;
  }
  function render() {
    panel.hidden = !state.loaded || !$("startup").hidden;
    if (panel.hidden) return;
    const workflow = $("workspace").classList.contains("knowledge-open");
    const [summary, label, selector, feedback] = workflow
      ? workflowStep()
      : explorerStep();
    const field = document.activeElement;
    const editing =
      workflow &&
      !state.busy &&
      !run &&
      field?.matches("#wf-python-fields input,#wf-python-fields select");
    $("guide-summary").textContent = editing && focusHelp ? focusHelp : summary;
    toggle.textContent = tr("Guide", "Помощник");
    toggle.setAttribute("aria-expanded", String(expanded));
    $("guide-details").hidden = !expanded;
    const callback = typeof selector === "function";
    const target = callback
      ? selector
      : selector && document.querySelector(selector);
    action.hidden = !target;
    if (target) {
      action.textContent = label;
      action.disabled = target.disabled || state.busy;
      action.onclick = () => {
        if (callback) target();
        else if (target.matches("input,textarea,pre")) {
          target.scrollIntoView({ block: "nearest" });
          target.focus();
        } else target.click();
        refresh();
      };
    }
    const actionHost = expanded ? $("guide-controls") : toggle.parentNode;
    if (action.parentNode !== actionHost) actionHost.append(action);
    if (!expanded) return;
    const alternate = $("guide-alternate");
    alternate.hidden =
      !workflow || state.busy || !!run || pythonFlow.stage === "check";
    if (!alternate.hidden) {
      const ready =
        outcome.saved ||
        diskStamp ||
        outcome.opened ||
        outcome.loss ||
        outcome.summary;
      alternate.textContent = ready
        ? tr("Export trained weights", "Экспортировать обученные веса")
        : tr("Open adapter…", "Открыть адаптер…");
      alternate.onclick = ready
        ? () => $("wf-python-export")?.click()
        : () => send("python_path", { field: "adapter" });
    }
    const compare = $("guide-compare");
    compare.hidden =
      !workflow ||
      state.busy ||
      !!run ||
      !(
        outcome.saved ||
        diskStamp ||
        outcome.opened ||
        outcome.loss ||
        outcome.summary
      );
    compare.textContent = tr(
      "See what changed in Explorer",
      "Посмотреть изменения в Explorer",
    );
    compare.onclick = () => window.adapterExplorer.open();
    const rows = progressRows(workflow);
    const byTarget = {
      "#wf-python-preview": "preview",
      "#wf-python-validate": "validate",
      "#wf-python-run": "train",
      "#wf-python-evaluate": "evaluate",
      "#wf-python-check": "check",
      "#wf-python-export": "export",
      "#wf-python-output + button": "train",
      "#wf-python-dataset + button": "preview",
      [checkTab]: "check",
      [trainTab]: "export",
    };
    const next = workflow
      ? run?.op ||
        (callback ? "check" : byTarget[selector]) ||
        outcome.failedOp ||
        "export"
      : { "#tokenize": "tokens", "#run-a": "base", "#tensor-filter": "sample" }[
          selector
        ] || rows[rows.length - 1][0];
    if (previousStep !== next) {
      selectedStep = "";
      previousStep = next;
    }
    const shown =
      rows.find(([id]) => id === selectedStep) ||
      rows.find(([id]) => id === next) ||
      rows[0];
    const complete = workflow
      ? {
          preview: outcome.previewRows != null,
          validate: outcome.validated,
          train: outcome.saved || diskStamp,
          evaluate: outcome.loss,
          check: outcome.summary,
          export: outcome.exported,
        }
      : {
          prompt: state.model.name,
          tokens:
            state.tokens.length && state.tokenPrompt === $("prompt").value,
          base: state.view.runs[0],
          sample: sampledTensor,
        };
    const needsReview = outcome.summary?.adapter;
    const activeFocus = document.activeElement?.dataset?.step;
    $("guide-steps").replaceChildren(
      ...rows.map(([id, label, status], index) => {
        const li = elem("li"),
          btn = elem("button"),
          current = id === next;
        const warning =
          workflow &&
          ((id === "preview" && outcome.previewError) ||
            (id === outcome.failedOp && outcome.error) ||
            (id === "check" &&
              needsReview &&
              (needsReview.review ||
                needsReview.passed < needsReview.scored)) ||
            (id === "train" &&
              outcome.trainedRecipe &&
              outcome.trainedRecipe !== recipe(pythonFlow.settings)));
        li.dataset.state = warning
          ? "review"
          : complete[id]
            ? "done"
            : current
              ? "current"
              : "pending";
        btn.append(
          elem("span", String(index + 1), "guide-number"),
          elem("span", label, "guide-name"),
          elem("span", status, "guide-state"),
        );
        btn.type = "button";
        btn.dataset.step = id;
        btn.setAttribute("aria-controls", "guide-insight");
        btn.setAttribute("aria-expanded", String(id === shown[0]));
        if (current) btn.setAttribute("aria-current", "step");
        btn.onclick = () => {
          selectedStep = id;
          render();
        };
        li.append(btn);
        return li;
      }),
    );
    if (activeFocus)
      $("guide-steps")
        .querySelector('[data-step="' + activeFocus + '"]')
        ?.focus({ preventScroll: true });
    $("guide-heading").textContent = shown[1];
    $("guide-evidence").textContent = shown[3];
    $("guide-feedback").textContent =
      shown[0] === next && feedback !== shown[3] ? feedback || "" : "";
    action.hidden = !target || shown[0] !== next;
    $("guide-alternate").hidden ||=
      shown[0] !== "export" && shown[0] !== "train";
    compare.hidden ||= shown[0] !== "train";
    $("guide-field").textContent = focusHelp;
    $("guide-field").hidden = !focusHelp;
  }
  toggle.onclick = () => {
    expanded = !expanded;
    try {
      localStorage.setItem("adaptml-guide-expanded", expanded ? "yes" : "no");
    } catch {}
    render();
  };
  document.addEventListener("focusin", (event) => {
    const id = event.target.id || "";
    const hints = {
      epochs: [
        "One epoch is one pass through train. Compare validation loss across recipes to decide whether additional passes help.",
        "Одна эпоха — проход по train. Сравните ошибку на validation, чтобы понять, нужны ли дополнительные проходы.",
      ],
      batch_size: [
        "Examples per batch controls how many examples contribute together. Smaller batches use less memory.",
        "Размер пакета задаёт, сколько примеров учитываются вместе. Меньший пакет требует меньше памяти.",
      ],
      accumulation: [
        "Accumulate several batches before updating the weights. This increases the effective batch size.",
        "Накапливайте градиенты нескольких пакетов перед обновлением весов. Так растёт эффективный размер пакета.",
      ],
      question: [
        "Enter the JSONL field containing the input to the model.",
        "Укажите имя поля JSONL с запросом для модели.",
      ],
      answer: [
        "Enter the JSONL field containing the expected response.",
        "Укажите имя поля JSONL с эталонным ответом.",
      ],
      dataset: [
        "Import your examples or open a bundled AML to try a small ready-made dataset.",
        "Импортируйте свои примеры или откройте комплектный AML с готовым датасетом.",
      ],
      rank: [
        "Rank controls adapter capacity. Compare ranks on the same validation set.",
        "Rank задаёт ёмкость адаптера. Сравнивайте разные ранги на одной validation.",
      ],
      learning_rate: [
        "Learning rate sets the size of each weight update. Compare one change at a time.",
        "Learning rate задаёт величину шага обновления весов. Сравнивайте по одному изменению за запуск.",
      ],
      warmup_ratio: [
        "Warmup gradually increases the learning rate at the start. After each epoch, AdaptML keeps the state with the lowest validation loss.",
        "Warmup плавно повышает learning rate в начале. После каждой эпохи AdaptML сохраняет состояние с наименьшей ошибкой на validation.",
      ],
      output: [
        "Use a new folder for training. For evaluation or export, select the folder of a trained adapter.",
        "При пустом поле папка создаётся автоматически. Для оценки или экспорта выберите папку уже обученного адаптера.",
      ],
      case: [
        "Zero runs all test cases. Enter a case number to inspect one example.",
        "Значение 0 включает все тестовые примеры. Введите номер, чтобы разобрать один пример.",
      ],
      scenario: [
        "The selected task changes the scoring rule in check.py.",
        "Выбранная задача меняет правило проверки в check.py.",
      ],
      prompt: [
        "Use the same prompt and generation settings when comparing runs.",
        "Для сравнения запусков используйте одинаковыми промпт и настройки генерации.",
      ],
    };
    const pair = hints[id.replace(/^wf-python-/, "")];
    if (!panel.contains(event.target)) {
      focusHelp = pair ? tr(...pair) : "";
      refresh();
    }
  });
  document.addEventListener("input", (event) => {
    const id = event.target.id,
      cfg = pythonFlow.settings;
    if (id === "wf-python-accumulation" || id === "wf-python-batch_size") {
      const batch = Number(cfg.batch_size || 1) * Number(cfg.accumulation || 1);
      if (Number.isFinite(batch))
        focusHelp =
          tr(
            "Effective examples per weight update: ",
            "Примеров на одно обновление весов: ",
          ) + batch;
    }
    if (id === "wf-python-epochs")
      focusHelp =
        tr("Training passes over train: ", "Проходов по train: ") +
        event.target.value +
        tr(
          ". Keep other settings fixed when comparing validation loss.",
          ". Для сравнения ошибки на validation оставьте остальные настройки прежними.",
        );
    if (id === "wf-python-rank")
      focusHelp =
        tr(
          "Each LoRA projection will use rank ",
          "Каждая LoRA-проекция получит ранг ",
        ) +
        event.target.value +
        tr(
          ". After training, Explorer shows the actual A and B dimensions.",
          ". После обучения в Explorer появятся фактические размеры A и B.",
        );
    if (id === "wf-python-case")
      focusHelp = Number(event.target.value)
        ? tr("Check only example ", "Проверить только пример ") +
          event.target.value
        : tr(
            "Check all held-out test cases.",
            "Проверить все отложенные тестовые примеры.",
          );
    if (
      ["wf-python-dataset", "wf-python-output", "wf-python-scenario"].includes(
        id,
      )
    )
      window.adapterExplorer?.clearInput();
    if (id === "wf-script-editor" && pythonFlow.stage === "check") {
      delete outcome.summary;
      outcome.checkChanged = true;
      remember();
    }
    refresh();
  });
  document.addEventListener("languagechange", () => {
    focusHelp = "";
    refresh();
  });
  document.addEventListener("click", (event) => {
    if (!panel.contains(event.target)) refresh();
  });
  refresh();
  return { start, onEvent, refresh };
})();
