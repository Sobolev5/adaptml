window.adapterExplorer = (() => {
  const tab = document.querySelector('[data-tab="adapter-view"]');
  const t = (en, ru) => (uiLanguage === "ru" ? ru : en);
  let result,
    pending,
    key = "",
    ready = false,
    problem = "",
    active = true,
    changedOnly = true;
  let index = 0,
    token = 0,
    point = 0,
    selected = "",
    exportPath = "",
    trainedPath = "";
  const cfg = () => pythonFlow.settings;
  const identity = () =>
    JSON.stringify([
      cfg().model,
      cfg().output,
      cfg().dataset,
      cfg().task,
      cfg().scenario,
      cfg().question,
      cfg().answer,
    ]);
  const name = () =>
    String(cfg().output || "")
      .split(/[\\/]/)
      .filter(Boolean)
      .pop() || "";
  const plot = createPlot(
    $("adapter-plot"),
    $("adapter-tooltip"),
    selectPoint,
    () => {},
  );
  function reset() {
    result = null;
    ready = false;
    key = "";
    problem = "";
    exportPath = "";
    trainedPath = "";
    tab.hidden = true;
    index = 0;
    token = 0;
    point = 0;
    selected = "";
    if (state.tab === "adapter-view") pickTab("console");
  }
  function launch(action, opts = {}) {
    if (state.busy || pending) return;
    pending = { action, key: identity() };
    problem = "";
    send("adapter_operation", {
      settings: { ...cfg() },
      options: { action, case: index, token, ...opts },
    });
    draw();
  }
  function open() {
    ready = true;
    tab.hidden = false;
    showResearch();
    if (state.tab !== "adapter-view") pickTab("adapter-view");
    if (!pending && key !== identity()) launch("compare");
  }
  function enterExplorer() {
    if (ready) {
      pickTab("adapter-view");
      if (key !== identity() && !pending) launch("compare");
    }
  }
  function onTab(which) {
    if (which === "adapter-view") {
      draw();
      requestAnimationFrame(drawPlot);
    }
    renderTree();
  }
  function onEvent(event, data) {
    if (
      event === "model" ||
      event === "python_example" ||
      event === "python_project_new"
    )
      reset();
    if (event === "python_path" && data.adapter) {
      reset();
      ready = true;
      tab.hidden = false;
    }
    if (event === "python_line") {
      let stage;
      try {
        stage = JSON.parse(data).stage;
      } catch {
        if (pending && /^[\w.]+(?:Error|Exception):/.test(String(data)))
          pending.detail = String(data);
        return;
      }
      if (
        pythonFlow.running &&
        cfg().operation === "train" &&
        /^Saved (?:adapter: )?/.test(stage || "")
      )
        trainedPath = cfg().output;
    }
    if (event === "status" && !data.busy && trainedPath) {
      if (
        !data.error &&
        data.message === "Python workflow completed" &&
        trainedPath === cfg().output
      ) {
        ready = true;
        key = "";
        result = null;
        tab.hidden = false;
      }
      trainedPath = "";
    }
    if (event === "adapter_result" && pending && pending.key === identity()) {
      if (data.exported) {
        exportPath = data.exported;
        showModal("Export weights", [
          elem("p", t("Saved to ", "Сохранено в ") + exportPath),
        ]);
      } else {
        result = data;
        key = identity();
        index = data.case;
        selected =
          data.modules.find((m) => moduleLayer(m.name) === data.layers[0])
            ?.name ||
          data.modules[0]?.name ||
          "";
        point = 0;
        renderTree();
      }
      draw();
    }
    if (
      event === "adapter_cancelled" ||
      (event === "status" &&
        pending &&
        !data.busy &&
        (data.error || data.message === "Python workflow completed"))
    ) {
      if (data?.error) problem = pending.detail || data.message;
      pending = null;
      draw();
      window.workspaceGuide?.refresh();
    }

    if (event === "python_preview" && key && key !== identity()) {
      result = null;
      key = "";
      draw();
    }
  }
  function exportDialog() {
    const choices = [
      [
        "adapter",
        t("Adapter only", "Только адаптер"),
        t(
          "Weights, base checksums and the adaptml Python package. Supply the original base folder.",
          "Веса, контрольные суммы базы и Python-пакет adaptml. Нужна исходная папка базы.",
        ),
      ],
      [
        "separate",
        t("Base + separate adapter", "База + отдельный адаптер"),
        t(
          "Includes the base and adaptml package. Load with enabled=True or False.",
          "Включает базу и пакет adaptml. Загружай с enabled=True или False.",
        ),
      ],
      [
        "merged",
        t("Merged model · Safetensors", "Объединённая модель · Safetensors"),
        t(
          "A standalone model folder. Export reopens it and verifies its weights.",
          "Самостоятельная папка модели. Экспорт повторно открывает её и сверяет веса.",
        ),
      ],
    ];
    const content = choices.map(([kind, title, detail]) => {
      const b = button("", () => {
        closeModal();
        launch("export", { kind });
      });
      b.dataset.exportKind = kind;
      b.className = "adapter-choice";
      b.append(elem("strong", title), elem("small", detail));
      return b;
    });
    if (
      /SmolLM2-135M-Instruct|Qwen2\.5-0\.5B-Instruct/i.test(cfg().model) &&
      pythonFlow.stage !== "check"
    ) {
      content.push(
        button(
          t(
            "Merged GGUF · verified template required",
            "Объединённый GGUF · нужен проверенный шаблон",
          ),
          () => {
            closeModal();
            cfg().operation = "export";
            pythonFlow.queued = true;
            pythonRefresh();
          },
        ),
      );
    }
    showModal("Export weights", content);
  }
  function moduleLayer(n) {
    return n.match(/(?:^|\.)(?:layers?|blocks?|h)\.(\d+)(?:\.|$)/)?.[1];
  }
  function selectPoint(i) {
    if (!result) return;
    point = i;
    const label = result.layers[i];
    selected =
      result.modules.find((m) => moduleLayer(m.name) === label)?.name || "";
    renderTree();
    draw();
    $("tree")
      .querySelector("[aria-current=true]")
      ?.scrollIntoView({ block: "nearest" });
    window.workspaceGuide?.refresh();
  }
  function renderAdapterTree() {
    if (state.tab !== "adapter-view") return false;
    const root = $("tree");
    root.replaceChildren();
    if (!result || key !== identity()) return true;
    const filter = button(
      t("Changed modules only", "Только изменённые модули"),
      () => {
        changedOnly = !changedOnly;
        renderTree();
      },
    );
    filter.setAttribute("aria-pressed", changedOnly);
    root.append(filter);
    const changed = new Map(result.modules.map((m) => [m.name, m]));
    const all = changedOnly
      ? [...changed.keys()]
      : [...new Set([...result.base_modules, ...changed.keys()])];
    const branches = new Map([["", root]]);
    for (const n of all.sort((a, b) =>
      a.localeCompare(b, undefined, { numeric: true }),
    )) {
      const parts = n.split(".");
      let parent = root,
        path = "";
      for (const part of parts.slice(0, -1)) {
        path = path ? path + "." + part : part;
        if (!branches.has(path)) {
          const d = elem("details");
          d.append(elem("summary", part));
          parent.append(d);
          branches.set(path, d);
        }
        parent = branches.get(path);
        if (selected.startsWith(path + ".")) parent.open = true;
      }
      const m = changed.get(n);
      const b = button(
        parts.at(-1) +
          (m
            ? m.rank
              ? " · LoRA r" + m.rank
              : " · " + t("trained", "обучено")
            : ""),
        () => {
          selected = n;
          const layer = moduleLayer(n);
          const ix = result.layers.indexOf(layer);
          if (ix >= 0) point = ix;
          for (const node of root.querySelectorAll("[aria-current]"))
            node.removeAttribute("aria-current");
          b.setAttribute("aria-current", "true");
          draw();
          window.workspaceGuide?.refresh();
        },
      );
      if (n === selected) b.setAttribute("aria-current", "true");
      parent.append(b);
      if (m && n === selected) {
        const info = m.rank
          ? "A " + m.a.join(" × ") + " · B " + m.b.join(" × ")
          : m.shape.join(" × ");
        parent.append(elem("small", info));
      }
    }
    if (!selected) root.querySelector("details")?.setAttribute("open", "");
    return true;
  }
  function drawPlot() {
    if (result)
      plot.update({
        a: result.a,
        b: active ? result.b : [],
        layer: point,
        labels: null,
      });
  }
  function draw() {
    const controls = $("adapter-controls");
    controls.replaceChildren();
    controls.append(
      elem(
        "strong",
        t("Adapter comparison", "Сравнение адаптера") + " · " + name(),
      ),
    );
    if (result && !result.probe_error) {
      const on = button(
        active
          ? t("Adapter on", "Адаптер включён")
          : t("Base only", "Только база"),
        () => {
          active = !active;
          draw();
          window.workspaceGuide?.refresh();
        },
      );
      on.setAttribute("aria-pressed", active);
      controls.append(on);
      const c = elem("select");
      c.setAttribute("aria-label", t("Test example", "Тестовый пример"));
      for (let i = 1; i <= result.count; i++)
        c.add(new Option(t("Example ", "Пример ") + i, i));
      c.value = index;
      c.disabled = !!pending;
      c.onchange = () => {
        index = Number(c.value);
        token = 0;
        launch("compare");
      };
      controls.append(c);
      if (result.tokens?.length) {
        const s = elem("select");
        s.setAttribute(
          "aria-label",
          t("Expected next token", "Ожидаемый следующий токен"),
        );
        result.tokens.forEach((v, i) =>
          s.add(new Option(i + 1 + " · " + v, i)),
        );
        s.value = token;
        s.disabled = !!pending;
        s.onchange = () => {
          token = Number(s.value);
          launch("compare");
        };
        controls.append(s);
      }
    }
    controls.append(button(t("Export…", "Экспорт…"), exportDialog));
    $("adapter-message").textContent =
      problem ||
      result?.probe_error ||
      (pending
        ? t("Reading model and adapter…", "Читаю модель и адаптер…")
        : result
          ? t(
              "Solid: base. Dashed: adapter. Drag to rotate. Click a point to reveal its module.",
              "Сплошная линия — база, пунктир — адаптер. Потяни для вращения, нажми точку для выбора модуля.",
            )
          : "");
    if (problem && !pending)
      controls.append(
        button(t("Retry comparison", "Повторить сравнение"), () =>
          launch("compare"),
        ),
      );
    $("adapter-analysis").hidden = !result;
    if (!result) return;
    const m = result.modules.find((v) => v.name === selected);
    const readout = $("adapter-readout");
    if (result.probe_error) {
      readout.textContent = m
        ? m.name +
          " · " +
          (m.rank
            ? "A " + m.a.join("×") + " · B " + m.b.join("×")
            : m.shape.join("×"))
        : "";
      $("adapter-predictions").replaceChildren();
      $("adapter-plot").parentElement.hidden = true;
      return;
    }
    $("adapter-plot").parentElement.hidden = false;
    readout.textContent =
      (result.prompt || "") +
      "\n" +
      t("Layer ", "Слой ") +
      result.layers[point];
    if (m)
      readout.textContent +=
        "\n" +
        t("Selected weight: ", "Выбранный вес: ") +
        m.name +
        " · ‖ΔW‖ / ‖W‖ " +
        (m.relative == null ? "—" : m.relative.toPrecision(3)) +
        (m.rank ? " · A " + m.a.join("×") + " · B " + m.b.join("×") : "");
    if (result.tokens?.length)
      readout.textContent +=
        "\nP(" +
        result.tokens[token] +
        ") · " +
        (100 * result.base_probability).toFixed(2) +
        "%" +
        (active
          ? " → " + (100 * result.adapter_probability).toFixed(2) + "%"
          : "");
    const preds = $("adapter-predictions");
    preds.replaceChildren();
    for (const [label, v] of [
      [t("Expected", "Эталон"), result.expected],
      [t("Base", "База"), result.base],
      ...(active ? [[t("Adapter", "Адаптер"), result.adapter]] : []),
    ]) {
      const row = elem("div");
      row.append(
        elem("strong", label),
        elem("p", typeof v === "string" ? v : JSON.stringify(v)),
      );
      preds.append(row);
    }
    if (active)
      preds.append(
        elem(
          "small",
          result.divergence
            ? t(
                "First different output token: ",
                "Первый различающийся выходной токен: ",
              ) + result.divergence
            : t(
                "Generated token sequences match.",
                "Последовательности выходных токенов совпали.",
              ),
        ),
      );
    drawPlot();
  }
  document.addEventListener("languagechange", () => {
    if (state.tab === "adapter-view") {
      renderTree();
      draw();
    }
  });
  return {
    open,
    enterExplorer,
    onTab,
    onEvent,
    renderTree: renderAdapterTree,
    exportDialog,
    clearInput: () => {
      index = 0;
      token = 0;
    },
    hint: () =>
      pending
        ? t(
            "Comparing the same input with and without the saved weights.",
            "Сравниваю один вход с сохранёнными весами и без них.",
          )
        : problem ||
          (!active
            ? t(
                "Only the base pass is visible. Enable the adapter to compare both trajectories.",
                "Сейчас виден только базовый прогон. Включи адаптер, чтобы сравнить обе траектории.",
              )
            : selected
              ? t("Selected: ", "Выбран модуль: ") +
                selected +
                t(
                  ". Compare the update norm with the activation shift on this example.",
                  ". Сопоставь норму поправки со сдвигом активаций на этом примере.",
                )
              : t(
                  "Select a point or open a module in the tree to inspect the learned update.",
                  "Выбери точку или раскрой модуль в дереве, чтобы увидеть обученную поправку.",
                )),
  };
})();
