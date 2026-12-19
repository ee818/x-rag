/* minidnn 工作台前端：无框架、无 CDN，所有图表用 canvas 手绘。 */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
// 实验记录里的测试准确率：新数据用 acc_mean（多种子均值），旧数据兼容 test_acc
const acc = e => (e.acc_mean !== undefined ? e.acc_mean : e.test_acc);

const INK = "#12304a", BODY = "#25364a", MUTED = "#6e8294",
      ACC = "#1c6fb8", ACC2 = "#2e8b6f", WARN = "#c0504d", LINE = "#dde5ef";

/* ---------------------------------------------------------------- 页签 */
function activate(panel) {
  const btn = $$(".tab").find(b => b.dataset.panel === panel) || $$(".tab")[0];
  $$(".tab").forEach(b => b.classList.toggle("active", b === btn));
  const id = "panel-" + btn.dataset.panel;
  $$(".panel").forEach(p => p.classList.toggle("active", p.id === id));
  if (btn.dataset.panel === "compare") ensureResults();
  if (btn.dataset.panel === "inner") ensureModel();
}

$$(".tab").forEach(btn => btn.addEventListener("click", () => {
  location.hash = btn.dataset.panel;
  activate(btn.dataset.panel);
}));

window.addEventListener("hashchange", () => activate(location.hash.slice(1) || "lab"));

/* 支持直接链接：#compare / #board / #inner，便于截图与讲解 */
if (location.hash) activate(location.hash.slice(1));

/* ------------------------------------------------------------ 画图基础 */
function axes(ctx, w, h, pad, opt) {
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = LINE;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();
  ctx.fillStyle = MUTED;
  ctx.font = "11px 'Microsoft YaHei',sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  (opt.xticks || []).forEach(t => {
    const x = pad.l + t.x * (w - pad.l - pad.r);
    ctx.fillText(t.label, x, h - pad.b + 6);
  });
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  (opt.yticks || []).forEach(t => {
    const y = h - pad.b - t.y * (h - pad.t - pad.b);
    ctx.fillText(t.label, pad.l - 6, y);
    ctx.strokeStyle = "#f0f4f9";
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
  });
}

function line(ctx, pts, pad, w, h, color, width) {
  if (!pts.length) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width || 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = pad.l + p.x * (w - pad.l - pad.r);
    const y = h - pad.b - p.y * (h - pad.t - pad.b);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
}

function legend(ctx, items, w, pad) {
  let x = pad.l + 8;
  ctx.font = "11.5px 'Microsoft YaHei',sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  items.forEach(it => {
    ctx.fillStyle = it.color;
    ctx.fillRect(x, 8, 14, 3);
    ctx.fillStyle = MUTED;
    ctx.fillText(it.label, x + 18, 10);
    x += 22 + ctx.measureText(it.label).width + 14;
  });
}

/* ------------------------------------------------------------ 训练面板 */
let pollTimer = null;

function drawTrain(curve, testAcc) {
  const cv = $("#cv-train");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, pad = { l: 42, t: 34, r: 46, b: 30 };
  axes(ctx, w, h, pad, {
    xticks: [{ x: 0, label: "1" }, { x: 1, label: "轮次" }],
    yticks: [{ y: 0, label: "0" }, { y: 0.5, label: "0.5" }, { y: 1, label: "1.0" }]
  });
  const ep = curve.epoch || [];
  if (!ep.length) {
    ctx.fillStyle = MUTED;
    ctx.textAlign = "center";
    ctx.fillText("点击「开始训练」后，这里实时绘制损失与准确率", w / 2, h / 2);
    return;
  }
  const n = ep.length;
  const lossMax = Math.max(...curve.train_loss, 0.6);
  const lossPts = curve.train_loss.map((v, i) => ({ x: i / Math.max(n - 1, 1), y: 1 - v / lossMax }));
  const trPts = (curve.train_acc || []).map((v, i) => ({ x: i / Math.max(n - 1, 1), y: v }));
  const vaPts = (curve.val_acc || []).map((v, i) => ({ x: i / Math.max(n - 1, 1), y: v }));
  line(ctx, lossPts, pad, w, h, WARN, 2);
  line(ctx, trPts, pad, w, h, ACC2, 2);
  line(ctx, vaPts, pad, w, h, ACC, 2.2);
  legend(ctx, [
    { label: "训练损失（归一）", color: WARN },
    { label: "训练准确率", color: ACC2 },
    { label: "验证准确率", color: ACC }
  ], w, pad);
  if (testAcc != null) {
    ctx.fillStyle = ACC;
    ctx.font = "bold 12px 'Microsoft YaHei',sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("测试 " + (testAcc * 100).toFixed(1) + "%", w - pad.r, h - pad.b - 8);
  }
}

async function startTrain() {
  const cfg = {
    model: $("#f-model").value,
    act: $("#f-act").value,
    optimizer: $("#f-opt").value,
    lr: parseFloat($("#f-lr").value),
    epochs: parseInt($("#f-epochs").value, 10),
    n: parseInt($("#f-n").value, 10)
  };
  $("#btn-train").disabled = true;
  $("#m-state").textContent = "训练中";
  $("#train-note").textContent = "正在计算前向与反向传播……";
  const r = await fetch("/api/train", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg)
  }).then(x => x.json());
  if (!r.ok) {
    $("#train-note").textContent = r.error || "启动失败";
    $("#btn-train").disabled = false;
    return;
  }
  clearInterval(pollTimer);
  pollTimer = setInterval(pollTrain, 400);
}

async function pollTrain() {
  const s = await fetch("/api/train/status").then(x => x.json());
  $("#m-epoch").textContent = s.epoch || "—";
  const va = (s.curve && s.curve.val_acc) || [];
  $("#m-val").textContent = va.length ? (va[va.length - 1] * 100).toFixed(1) + "%" : "—";
  $("#m-test").textContent = s.acc != null ? (s.acc * 100).toFixed(1) + "%" : "—";
  drawTrain(s.curve || {}, s.acc);
  if (!s.running) {
    clearInterval(pollTimer);
    $("#btn-train").disabled = false;
    $("#m-state").textContent = s.error ? "出错" : "完成";
    $("#train-note").textContent = s.error
      ? ("训练失败：" + s.error)
      : "训练结束，可切换超参数再跑一次，对比曲线形状。";
  }
}

$("#btn-train").addEventListener("click", startTrain);
// 演示用：带 train=1 打开即跑一次默认配置，省得现场手点
if (location.search.indexOf("train=1") >= 0) startTrain();
drawTrain({}, null);

/* ------------------------------------------------------------ 对比实验 */
let resultsLoaded = false;

async function ensureResults() {
  if (resultsLoaded) return;
  const data = await fetch("/api/results").then(x => x.json());
  if (data.ok === false) return;
  resultsLoaded = true;
  // 训练耗时提示按实测值给，避免写死一个和结果对不上的秒数
  const dv = data.derived || {};
  if (dv.mlp_sec_per_epoch && dv.cnn_sec_per_epoch) {
    $("#train-note").textContent = "首次训练会现算，MLP 约 "
      + dv.mlp_sec_per_epoch.toFixed(1) + " s/轮，CNN 约 "
      + dv.cnn_sec_per_epoch.toFixed(1) + " s/轮。";
  }
  renderDepth(data);
  renderOpt(data);
  renderReg(data);
  renderSummary(data);
  renderCM(data);
}

function barChart(id, labels, values, colors, opt) {
  const cv = $(id), ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, pad = { l: 46, t: 30, r: 14, b: 52 };
  const maxV = opt.max || Math.max(...values) * 1.15;
  axes(ctx, w, h, pad, {
    yticks: opt.yticks || [{ y: 0, label: "0" }, { y: 0.5, label: (maxV / 2).toFixed(2) }, { y: 1, label: maxV.toFixed(2) }]
  });
  const n = values.length;
  const slot = (w - pad.l - pad.r) / n;
  values.forEach((v, i) => {
    const bw = slot * 0.52;
    const x = pad.l + slot * i + (slot - bw) / 2;
    const y = h - pad.b - (v / maxV) * (h - pad.t - pad.b);
    ctx.fillStyle = colors[i % colors.length];
    ctx.fillRect(x, y, bw, h - pad.b - y);
    ctx.fillStyle = INK;
    ctx.font = "11px Consolas,monospace";
    ctx.textAlign = "center";
    ctx.fillText(opt.fmt ? opt.fmt(v) : v.toFixed(3), x + bw / 2, y - 6);
    ctx.fillStyle = MUTED;
    ctx.font = "11px 'Microsoft YaHei',sans-serif";
    ctx.fillText(labels[i], pad.l + slot * i + slot / 2, h - pad.b + 8);
  });
}

function renderDepth(d) {
  const rows = d.experiments.depth;
  barChart("#cv-depth", rows.map(r => r.tag.replace(/（.*?）/g, "").replace(/个隐藏层 ?/, "")),
    rows.map(r => acc(r)), [ACC, "#3c86c9", ACC2, "#12304a"],
    { max: 1, fmt: v => (v * 100).toFixed(1) + "%" });
}

function renderOpt(d) {
  const cv = $("#cv-opt"), ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, pad = { l: 38, t: 34, r: 12, b: 28 };
  axes(ctx, w, h, pad, {
    yticks: [{ y: 0, label: "0.5" }, { y: 0.5, label: "0.75" }, { y: 1, label: "1.0" }],
    xticks: [{ x: 0, label: "1 轮" }, { x: 1, label: "末轮" }]
  });
  const colors = { sgd: "#9db4c8", momentum: ACC2, rmsprop: "#d99b28", adam: ACC };
  d.experiments.optimizer.forEach(r => {
    const c = r.curve;
    const n = c.epoch.length;
    // 把 0.5~1.0 映射到 0~1
    const pts = c.val_acc.map((v, i) => ({ x: i / Math.max(n - 1, 1), y: (v - 0.5) / 0.5 }));
    line(ctx, pts, pad, w, h, colors[r.tag] || ACC, 2);
  });
  legend(ctx, [
    { label: "SGD", color: colors.sgd }, { label: "Momentum", color: colors.momentum },
    { label: "RMSProp", color: colors.rmsprop }, { label: "Adam", color: colors.adam }
  ], w, pad);
}

function renderReg(d) {
  const rows = d.experiments.regularization;
  const cv = $("#cv-reg"), ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, pad = { l: 40, t: 34, r: 12, b: 56 };
  const maxV = 0.06;
  axes(ctx, w, h, pad, {
    yticks: [{ y: 0, label: "0" }, { y: 0.5, label: "3%" }, { y: 1, label: "6%" }]
  });
  const slot = (w - pad.l - pad.r) / rows.length;
  rows.forEach((r, i) => {
    const v = Math.max(r.train_test_gap, 0);
    const bw = slot * 0.5;
    const x = pad.l + slot * i + (slot - bw) / 2;
    const y = h - pad.b - Math.min(v / maxV, 1) * (h - pad.t - pad.b);
    ctx.fillStyle = v > 0.03 ? WARN : ACC2;
    ctx.fillRect(x, y, bw, h - pad.b - y);
    ctx.fillStyle = INK;
    ctx.font = "11px Consolas,monospace";
    ctx.textAlign = "center";
    ctx.fillText((v * 100).toFixed(2) + "%", x + bw / 2, y - 6);
    ctx.fillStyle = MUTED;
    ctx.font = "11px 'Microsoft YaHei',sans-serif";
    const label = r.tag.replace("Dropout ", "D ").replace(" + 早停", "＋早停");
    ctx.fillText(label, pad.l + slot * i + slot / 2, h - pad.b + 8);
  });
  legend(ctx, [{ label: "训练-测试准确率差（越小越好）", color: MUTED }], w, pad);
}

function renderSummary(d) {
  const e = d.experiments;
  const mlp = e.cnn_vs_mlp[0], cnn = e.cnn_vs_mlp[1];
  const rows = [
    ["逻辑回归（无隐藏层）", (acc(e.depth[0]) * 100).toFixed(2) + "%"],
    ["MLP 三层", (acc(mlp) * 100).toFixed(2) + "%"],
    ["CNN 6@3×3", (acc(cnn) * 100).toFixed(2) + "%"],
    ["宏平均 F1（CNN）", e.errors.macro_f1.toFixed(4)],
    ["测试集错分样本", e.errors.n_wrong + " / " + d.meta.test],
    ["梯度检验最大相对误差", e.gradcheck.mlp.max_rel_err.toExponential(1)],
    ["最优优化器", e.optimizer.slice().sort((a, b) => acc(b) - acc(a))[0].tag],
    ["数据增强增益", ((acc(e.augment[1]) - acc(e.augment[0])) * 100).toFixed(2) + " pp"]
  ];
  $("#tbl-summary").innerHTML = rows.map(([k, v]) =>
    `<tr><td>${k}</td><td class="num"><b>${v}</b></td></tr>`).join("");
}

function renderCM(d) {
  const cm = d.experiments.errors.confusion;
  const cv = $("#cv-cm"), ctx = cv.getContext("2d");
  const n = 10, pad = 30, size = cv.width - pad - 14;
  const cell = size / n;
  ctx.clearRect(0, 0, cv.width, cv.height);
  const maxV = Math.max(...cm.flat());
  ctx.font = "11px Consolas,monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = cm[i][j];
      const a = v / maxV;
      ctx.fillStyle = i === j
        ? `rgba(46,139,111,${0.12 + 0.72 * a})`
        : `rgba(192,80,77,${0.10 + 0.85 * a})`;
      ctx.fillRect(pad + j * cell, 4 + i * cell, cell - 1.5, cell - 1.5);
      if (v > 0 && a > 0.25) {
        ctx.fillStyle = "#fff";
        ctx.fillText(v, pad + j * cell + cell / 2, 4 + i * cell + cell / 2);
      }
    }
    ctx.fillStyle = MUTED;
    ctx.textAlign = "right";
    ctx.fillText(i, pad - 6, 4 + i * cell + cell / 2);
    ctx.textAlign = "center";
    ctx.fillText(i, pad + i * cell + cell / 2, 4 + n * cell + 10);
  }
  ctx.fillStyle = MUTED;
  ctx.font = "11px 'Microsoft YaHei',sans-serif";
  ctx.fillText("预测", pad + size / 2, 4 + n * cell + 26);
  ctx.save();
  ctx.translate(10, 4 + size / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("真实", 0, 0);
  ctx.restore();
}

/* ------------------------------------------------------------ 手写板 */
const drawCv = $("#cv-draw"), dctx = drawCv.getContext("2d");
let painting = false, hasInk = false;

function resetBoard() {
  dctx.fillStyle = "#0f1117";
  dctx.fillRect(0, 0, drawCv.width, drawCv.height);
  dctx.strokeStyle = "#1b1f2a";
  dctx.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    const p = i * drawCv.width / 8;
    dctx.beginPath(); dctx.moveTo(p, 0); dctx.lineTo(p, drawCv.height); dctx.stroke();
    dctx.beginPath(); dctx.moveTo(0, p); dctx.lineTo(drawCv.width, p); dctx.stroke();
  }
  hasInk = false;
  $("#pred-digit").textContent = "—";
  $("#pred-conf").textContent = "等待输入";
  $("#probs").innerHTML = "";
  draw8(new Array(64).fill(0));
}

resetBoard();

function pos(e) {
  const r = drawCv.getBoundingClientRect();
  const t = e.touches ? e.touches[0] : e;
  return { x: (t.clientX - r.left) * drawCv.width / r.width,
           y: (t.clientY - r.top) * drawCv.height / r.height };
}

function strokeTo(p) {
  dctx.strokeStyle = "#ffffff";
  dctx.lineWidth = 26;
  dctx.lineCap = "round";
  dctx.lineJoin = "round";
  dctx.shadowColor = "#ffffff";
  dctx.shadowBlur = 6;
  dctx.lineTo(p.x, p.y);
  dctx.stroke();
  dctx.beginPath();
  dctx.moveTo(p.x, p.y);
  hasInk = true;
}

drawCv.addEventListener("pointerdown", e => {
  painting = true;
  const p = pos(e);
  dctx.beginPath();
  dctx.moveTo(p.x, p.y);
  strokeTo(p);
  drawCv.setPointerCapture(e.pointerId);
});
drawCv.addEventListener("pointermove", e => { if (painting) strokeTo(pos(e)); });
drawCv.addEventListener("pointerup", () => { painting = false; dctx.beginPath(); });

function toGrid8() {
  const img = dctx.getImageData(0, 0, drawCv.width, drawCv.height).data;
  const cell = drawCv.width / 8;
  const grid = [];
  for (let gy = 0; gy < 8; gy++) {
    for (let gx = 0; gx < 8; gx++) {
      let sum = 0, cnt = 0;
      for (let y = Math.floor(gy * cell); y < Math.floor((gy + 1) * cell); y += 2) {
        for (let x = Math.floor(gx * cell); x < Math.floor((gx + 1) * cell); x += 2) {
          const i = (y * drawCv.width + x) * 4;
          sum += img[i];                        // 只取 R 通道（白色笔画）
          cnt++;
        }
      }
      grid.push(sum / cnt / 255);               // 0~1
    }
  }
  return grid;
}

function draw8(vec) {
  const cv = $("#cv-8"), ctx = cv.getContext("2d");
  const cell = cv.width / 8;
  ctx.fillStyle = "#0f1117";
  ctx.fillRect(0, 0, cv.width, cv.height);
  for (let i = 0; i < 64; i++) {
    const v = Math.min(1, vec[i]);
    const y = Math.floor(i / 8), x = i % 8;
    ctx.fillStyle = `rgb(${Math.round(255 * v)},${Math.round(255 * v)},${Math.round(255 * v)})`;
    ctx.fillRect(x * cell, y * cell, cell - 1, cell - 1);
  }
}

async function predict() {
  if (!hasInk) { $("#pred-conf").textContent = "先写一个数字"; return; }
  const grid = toGrid8();
  const max = Math.max(...grid);
  const pixels = grid.map(v => (max > 0 ? Math.round(16 * v / max) : 0));
  draw8(grid);
  const r = await fetch("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pixels })
  }).then(x => x.json());
  if (!r.ok) { $("#pred-conf").textContent = r.error || "模型未就绪"; return; }
  $("#pred-digit").textContent = r.pred;
  $("#pred-conf").textContent = "置信度 " + (r.probs[r.pred] * 100).toFixed(1) + "%";
  $("#probs").innerHTML = r.probs.map((p, i) =>
    `<div class="bar ${i === r.pred ? "hot" : ""}">
       <i>${i}</i><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
       <b>${(p * 100).toFixed(1)}%</b></div>`).join("");
}

// 测试集第 8 条的真实笔迹（真值 7），用于课堂演示与截图，省得现场现写
const SAMPLE_7 = [0, 0, 7, 8, 13, 16, 15, 1, 0, 0, 7, 7, 4, 11, 12, 0,
                  0, 0, 0, 0, 8, 13, 1, 0, 0, 4, 8, 8, 15, 15, 6, 0,
                  0, 2, 11, 15, 15, 4, 0, 0, 0, 0, 0, 16, 5, 0, 0, 0,
                  0, 0, 9, 15, 1, 0, 0, 0, 0, 0, 13, 5, 0, 0, 0, 0];

function loadSample() {
  const cell = drawCv.width / 8;
  dctx.shadowBlur = 0;
  dctx.fillStyle = "#0f1117";
  dctx.fillRect(0, 0, drawCv.width, drawCv.height);
  for (let i = 0; i < 64; i++) {
    const v = SAMPLE_7[i] / 16;
    if (v <= 0.02) continue;
    const g = Math.round(255 * v);
    dctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")";
    dctx.fillRect((i % 8) * cell, Math.floor(i / 8) * cell, cell, cell);
  }
  hasInk = true;
  predict();
}

$("#btn-sample").addEventListener("click", loadSample);
$("#btn-clear").addEventListener("click", resetBoard);
$("#btn-predict").addEventListener("click", predict);
if (location.search.indexOf("sample=1") >= 0) loadSample();

/* ------------------------------------------------------------ 模型剖析 */
let modelLoaded = false;

async function ensureModel() {
  if (modelLoaded) return;
  const r = await fetch("/api/model").then(x => x.json());
  if (!r.ok) {
    $("#kernels").innerHTML = "<p class='note'>尚未生成 results/model_cnn.json</p>";
    return;
  }
  modelLoaded = true;
  $("#param-count").textContent = r.params.toLocaleString();
  const box = $("#kernels");
  box.innerHTML = "";
  r.kernels.forEach((k, idx) => {
    const fig = document.createElement("figure");
    const cv = document.createElement("canvas");
    cv.width = 96; cv.height = 96;
    fig.appendChild(cv);
    const cap = document.createElement("figcaption");
    cap.textContent = "核 " + (idx + 1);
    fig.appendChild(cap);
    box.appendChild(fig);
    paintMatrix(cv, k, 3);
  });
  const wbox = $("#weights");
  wbox.innerHTML = "";
  r.first_layer.forEach(row => {
    const cv = document.createElement("canvas");
    cv.width = 64; cv.height = 64;
    wbox.appendChild(cv);
    paintMatrix(cv, reshape(row, 8, 8), 8);
  });
}

function reshape(flat, r, c) {
  const out = [];
  for (let i = 0; i < r; i++) out.push(flat.slice(i * c, (i + 1) * c));
  return out;
}

function paintMatrix(cv, mat, n) {
  const ctx = cv.getContext("2d");
  const max = Math.max(...mat.flat().map(Math.abs)) || 1;
  const cell = cv.width / n;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = mat[i][j] / max;
      const a = Math.min(1, Math.abs(v));
      ctx.fillStyle = v >= 0
        ? `rgba(28,111,184,${0.08 + 0.86 * a})`
        : `rgba(192,80,77,${0.08 + 0.86 * a})`;
      ctx.fillRect(j * cell, i * cell, cell, cell);
    }
  }
}
