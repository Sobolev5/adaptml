function createPlot(canvas, tooltip, onLayer, onCoordinate) {
  const gfx = canvas.getContext("2d");
  let drag = null,
    hits = [],
    frame = 0;
  let state = {
    a: [],
    b: [],
    layer: 14,
    values: [],
    muted: [],
    mode: "trajectory",
    projection: "pca",
  };
  const defaults = () => ({ yaw: -0.23, pitch: 0.42, zoom: 1 });
  let camera = defaults();
  const colors = ["#0757f1", "#f98400"];
  const muted = "#65717f";
  const point = (x, y) => [x, y];
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  function line(a, b, color, width = 1) {
    gfx.beginPath();
    gfx.moveTo(a[0], a[1]);
    gfx.lineTo(b[0], b[1]);
    gfx.lineWidth = width;
    gfx.strokeStyle = color;
    gfx.stroke();
  }
  function dot(p, r, color, outline = false) {
    gfx.beginPath();
    gfx.arc(p[0], p[1], r, 0, Math.PI * 2);
    if (outline) {
      gfx.lineWidth = 1.6;
      gfx.strokeStyle = color;
      gfx.stroke();
    } else {
      gfx.fillStyle = color;
      gfx.fill();
    }
  }
  function label(msg, p, color = "#28323f", align = "left") {
    gfx.textAlign = align;
    gfx.textBaseline = "middle";
    gfx.fillStyle = color;
    gfx.font = "13px Segoe UI";
    gfx.fillText(uiT(msg), p[0], p[1]);
  }
  function annotation(message, p, bounds, side = 1) {
    gfx.font = "13px Segoe UI";
    const width = gfx.measureText(uiT(message)).width + 14;
    const px = Math.max(
      4,
      Math.min(bounds[0] - width - 4, p[0] + (side < 0 ? -width - 13 : 13)),
    );
    const py = Math.max(4, Math.min(bounds[1] - 23, p[1] - 37));
    line(p, [side < 0 ? px + width : px, py + 20], "#46586d");
    gfx.beginPath();
    gfx.roundRect(px, py, width, 22, 4);
    gfx.fillStyle = "#f8fafc";
    gfx.fill();
    gfx.strokeStyle = "#929eac";
    gfx.lineWidth = 1;
    gfx.stroke();
    label(message, [px + 7, py + 11]);
  }
  function trajectory(w, h) {
    const groups = [state.a, state.b];
    const axes = [0, 1, 2].map((j) =>
      Math.max(1, ...groups.flat().map((p) => Math.abs(p[j]))),
    );
    const max = Math.max(...axes);
    const extent = state.projection === "normalized" ? axes : [max, max, max];
    const sy = Math.sin(camera.yaw),
      cy = Math.cos(camera.yaw);
    const sp = Math.sin(camera.pitch),
      cp = Math.cos(camera.pitch);
    const sx = (w - 85) * 0.34 * camera.zoom;
    const syPixels = (h - 24) * 0.33 * camera.zoom;
    const flat = state.projection === "xy";
    const project = ([x, y, z]) =>
      flat
        ? [w * 0.49 + sx * x, h * 0.5 - syPixels * y]
        : [
            w * 0.49 + sx * (cy * x - sy * y),
            h * 0.5 + syPixels * ((sy * x + cy * y) * sp - z * cp),
          ];
    const low = -1,
      high = 1,
      grid = "#d4dae1";
    if (flat) {
      for (let i = 0; i <= 8; i++) {
        const n = -1 + i / 4;
        line(project([n, -1, 0]), project([n, 1, 0]), grid);
        line(project([-1, n, 0]), project([1, n, 0]), grid);
      }
      label("PC1", project([1.13, -1, 0]), muted);
      label("PC2", project([-1, 1.14, 0]), muted);
    } else {
      for (let i = 0; i <= 8; i++) {
        const t = low + i / 4;
        line(project([t, low, low]), project([t, high, low]), grid);
        line(project([low, t, low]), project([high, t, low]), grid);
        line(project([t, high, low]), project([t, high, high]), grid);
        line(project([low, high, t]), project([high, high, t]), grid);
        line(project([low, t, low]), project([low, t, high]), grid);
        line(project([low, low, t]), project([low, high, t]), grid);
      }
      const edge = "#495360";
      line(project([low, low, low]), project([high, low, low]), edge, 1.15);
      line(project([high, low, low]), project([high, high, low]), edge, 1.15);
      line(project([low, low, low]), project([low, low, high]), edge, 1.15);
      if (w > 360) {
        let tick = (i, a) => {
          const v = (i * extent[a]) / 2;
          return Math.abs(v) >= 1000
            ? v.toExponential(0)
            : v.toFixed(Math.abs(v) < 10 ? 1 : 0);
        };
        for (let i = -2; i <= 2; i++) {
          const t = i / 2,
            a = project([t, low, low]),
            b = project([high, t, low]),
            c = project([low, low, t]);
          label(tick(i, 0), point(a[0], a[1] + 13), muted, "center");
          label(tick(i, 1), point(b[0] + 7, b[1] + 5), muted);
          label(tick(i, 2), point(c[0] - 8, c[1]), muted, "right");
        }
        const a = project([0, low, low]),
          b = project([high, 0.34, low]),
          c = project([low, low, 0.5]);
        label("PC1", [a[0], a[1] + 33]);
        label("PC2", [b[0] + 32, b[1] + 4]);
        label("PC3", [c[0] - 47, c[1]]);
      }
    }
    if (!groups[0].length && !groups[1].length) {
      label(
        "Запустите прогон и выберите токен",
        [w / 2, h / 2],
        muted,
        "center",
      );
      return;
    }
    const lastLabels = [],
      startLabels = [];
    groups.forEach((group, slot) => {
      const paths = group.map((p) =>
        project(p.map((v, i) => (0.86 * v) / extent[i])),
      );
      const layerColor = (i) =>
        "hsl(" +
        (218 - (173 * i) / Math.max(1, paths.length - 1)) +
        " 75% " +
        (slot ? 34 : 45) +
        "%)";
      if (slot) gfx.setLineDash([5, 3]);
      paths
        .slice(1)
        .forEach((p, i) => line(paths[i], p, layerColor(i + 1), 2.3));
      if (slot) gfx.setLineDash([]);
      paths.forEach((p, i) => {
        const isSelected = i === state.layer;
        dot(p, isSelected ? 5.5 : 3.9, layerColor(i), slot === 1);
        if (isSelected) {
          dot(p, 3, "#122134");
          dot(p, 7.4, colors[slot], true);
        }
        hits.push({ p, index: i, run: slot, vector: group[i] });
      });
      if (paths.length) {
        startLabels.push(paths[0]);
        lastLabels.push([paths.length - 1, paths.at(-1)]);
      }
    });
    const first = startLabels[0];
    if (first && first[0] < w)
      annotation(state.labels?.[0] ?? "Слой 0", first, [w, h], -1);
    const selected = hits.find((x) => x.index === state.layer);
    if (selected && state.layer !== 0 && state.layer !== groups[0].length - 1)
      annotation(
        state.labels?.[state.layer] ?? "Слой " + state.layer,
        selected.p,
        [w, h],
        -1,
      );
    lastLabels.forEach(([index, p], i) => {
      if (i === 0 || distance(p, lastLabels[0][1]) > 32)
        annotation(state.labels?.[index] ?? "Слой " + index, p, [w, h]);
    });
  }
  function dimensions(w, h) {
    if (!state.values.length) {
      label("Выберите токен и слой", [w / 2, h / 2], muted, "center");
      return;
    }
    const size = state.values.length,
      extent = Math.max(1e-6, ...state.values.map((v) => Math.abs(v)));
    const x = (i) => 43 + (i * (w - 65)) / Math.max(1, size - 1);
    const y = (v) => h / 2 - (v / extent) * (h / 2 - 34);
    for (let i = -2; i <= 2; i++) {
      const value = (i * extent) / 2;
      line([41, y(value)], [w - 20, y(value)], "#d2dae4");
      label(value.toPrecision(2), [36, y(value)], muted, "right");
    }
    state.values.forEach((v, i) => {
      const p = [x(i), y(v)];
      dot(
        p,
        state.muted.includes(i) ? 3.7 : 1.9,
        state.muted.includes(i) ? "#be251e" : colors[v >= 0 ? 0 : 1],
        state.muted.includes(i),
      );
      hits.push({ p, index: i, value: v });
    });
    label(
      state.a.length && state.b.length
        ? "B − A · клик по координате переключает Knockout"
        : "Активация · клик переключает Knockout",
      [w / 2, h - 13],
      muted,
      "center",
    );
  }
  function paint() {
    frame = 0;
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    const width = Math.round(w * dpr),
      height = Math.round(h * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gfx.setTransform(dpr, 0, 0, dpr, 0, 0);
    gfx.clearRect(0, 0, w, h);
    hits = [];
    if (state.mode === "trajectory") trajectory(w, h);
    else dimensions(w, h);
  }
  function draw() {
    if (!frame) frame = requestAnimationFrame(paint);
  }
  const inside = (e) => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  const nearest = (e) => {
    const xy = inside(e);
    return hits.reduce(
      (best, p) =>
        distance(xy, p.p) < (best ? distance(xy, best.p) : 10) ? p : best,
      null,
    );
  };
  canvas.addEventListener("pointerdown", (e) => {
    drag = { from: inside(e), moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    const p = inside(e);
    if (drag && state.mode === "trajectory") {
      const dx = p[0] - drag.from[0],
        dy = p[1] - drag.from[1];
      if (drag.moved || Math.hypot(dx, dy) > 3) {
        camera.yaw += dx * 0.009;
        camera.pitch = Math.max(
          -1.35,
          Math.min(1.35, camera.pitch + dy * 0.009),
        );
        drag = { from: p, moved: true };
        draw();
      }
      tooltip.hidden = true;
      return;
    }
    const hit = nearest(e);
    tooltip.hidden = !hit;
    if (hit) {
      tooltip.textContent =
        state.mode === "trajectory"
          ? String.fromCharCode(65 + hit.run) +
            " · слой " +
            hit.index +
            "\n" +
            hit.vector.map((v) => v.toFixed(2)).join(" / ")
          : "Координата " + hit.index + "\n" + hit.value.toFixed(5);
      tooltip.style.left =
        Math.max(8, Math.min(p[0] + 12, canvas.clientWidth - 164)) + "px";
      tooltip.style.top =
        Math.max(8, Math.min(p[1] - 44, canvas.clientHeight - 45)) + "px";
    }
  });
  canvas.addEventListener("pointerup", (e) => {
    const hit = !drag?.moved && nearest(e);
    drag = null;
    if (hit) {
      if (state.mode === "trajectory") onLayer(hit.index);
      else onCoordinate(hit.index);
    }
  });
  canvas.addEventListener("pointercancel", () => {
    drag = null;
  });
  canvas.addEventListener("pointerleave", () => {
    tooltip.hidden = true;
  });
  function zoom(factor) {
    if (state.mode !== "trajectory") return;
    camera.zoom = Math.min(3, Math.max(0.5, camera.zoom * factor));
    draw();
  }
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!e.ctrlKey || state.mode !== "trajectory") return;
      e.preventDefault();
      zoom(Math.exp(-e.deltaY * 0.0017));
    },
    { passive: false },
  );
  new ResizeObserver(draw).observe(canvas);
  document.addEventListener("languagechange", draw);
  return {
    update(next) {
      state = { ...state, ...next };
      draw();
    },
    reset() {
      camera = defaults();
      draw();
    },
    zoom,
  };
}
