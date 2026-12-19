/* 知识图谱多跳推理智能体 · 前端交互（原生 JS，无第三方库） */
'use strict';

const TYPE_COLOR = {
  '设备': '#4da3ff', '部件': '#7ec8ff', '症状': '#ffb84d', '原因': '#ff7b72',
  '措施': '#35d39a', '备件': '#b48bff', '角色': '#5ad1c8', '系统': '#8ea3c0',
  '环境': '#f0d264', '文档': '#6b7f9e', '工单': '#6b7f9e', '厂商': '#6b7f9e'
};
let ORDER_HIT = [];
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

async function api(path) {
  const r = await fetch(path);
  const j = await r.json();
  if (j.error) throw new Error(j.error);
  return j;
}

/* ---------------- tab 切换 ---------------- */
$$('.tab').forEach(t => t.addEventListener('click', () => {
  $$('.tab').forEach(x => x.classList.toggle('active', x === t));
  $$('.panel').forEach(p => p.classList.toggle('active', p.id === 'panel-' + t.dataset.tab));
  if (t.dataset.tab === 'compare') loadBench();
  if (t.dataset.tab === 'evolve') loadGA();
  if (t.dataset.tab === 'model') loadModels();
  redrawAll();
}));

/* ---------------- 顶部元信息 ---------------- */
let META = null;
async function loadMeta() {
  META = await api('/api/meta');
  $('#m-ent').textContent = META.kg.entities;
  $('#m-tri').textContent = META.kg.triples;
  $('#m-q').textContent = META.queries.length;
  $('#m-f1').textContent = META.ga_fitness.toFixed(1);
  const box = $('#presets');
  ['Q01', 'Q04', 'Q02', 'Q13', 'Q17'].forEach(qid => {
    const q = META.queries.find(x => x.qid === qid);
    if (!q) return;
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = q.text.replace(/[？?]$/, '');
    b.title = q.text;
    b.onclick = () => { $('#question').value = q.text; run(); };
    box.appendChild(b);
  });
}

/* ---------------- 推理 ---------------- */
let STRATEGY = 'astar';
$$('#strategy button').forEach(b => b.addEventListener('click', () => {
  $$('#strategy button').forEach(x => x.classList.toggle('on', x === b));
  STRATEGY = b.dataset.v;
}));
$('#hops').addEventListener('input', e => $('#hops-val').textContent = e.target.value);
$('#run').addEventListener('click', run);

async function run() {
  const btn = $('#run');
  const text = $('#question').value.trim();
  if (!text) return;
  btn.disabled = true; btn.textContent = '推理中…';
  try {
    const p = new URLSearchParams({ q: text, strategy: STRATEGY, hops: $('#hops').value });
    const res = await api('/api/reason?' + p.toString());
    render(res);
  } catch (e) {
    $('#answer').textContent = '运行失败：' + e.message;
  } finally {
    btn.disabled = false; btn.textContent = '运行推理';
  }
}

function nodeBox(name, type, cls) {
  return `<div class="nb ${cls}"><b>${name}</b><i>${type || ''}</i></div>`;
}

function render(res) {
  const r = res.result || {};
  $('#answer').textContent = res.ok ? r.answer : '（未找到答案）';
  $('#k-conf').textContent = res.ok ? (res.confidence * 100).toFixed(1) + '%' : '—';
  $('#k-hops').textContent = res.ok ? r.hops : '—';
  $('#k-exp').textContent = r.expanded ?? '—';
  $('#k-ms').textContent = res.total_ms;

  const chain = $('#chain');
  if (res.ok) {
    const parts = [];
    r.node_names.forEach((nm, i) => {
      if (i > 0) parts.push(`<div class="arw"><span>${r.rel_names[i - 1]}</span><div class="line"></div></div>`);
      const t = nodeType(nm);
      const cls = i === 0 ? 'head' : (i === r.node_names.length - 1 ? 'goal' : '');
      parts.push(nodeBox(nm, t, cls));
    });
    chain.innerHTML = parts.join('');
  } else {
    chain.innerHTML = '<div class="empty">未找到满足约束的路径</div>';
  }
  $('#explain').innerHTML = res.explanation || '';
  $('#res-meta').innerHTML = [
    `<span>策略 <b>${res.strategy || '—'}</b></span>`,
    `<span>命中标准答案 <b>${res.hit ? '是' : '否'}</b></span>`,
    `<span>候选路径 <b>${(res.candidates || []).length}</b></span>`,
    `<span>反思 <b>${(res.reflections || []).length}</b> 次</span>`,
    `<span>分段搜索 <b>${(res.steps || []).some(x => x.detail && x.detail.segmented) ? '开启' : '关闭'}</b></span>`
  ].join('');

  /* 证据链 */
  const ev = $('#evidence');
  if (res.ok) {
    ev.innerHTML = r.node_names.slice(1).map((nm, i) =>
      `<li>${r.node_names[i]} <span style="color:#7ea6d8">—(${r.rel_names[i]})→</span> <b>${nm}</b></li>`).join('');
  } else ev.innerHTML = '<li class="empty">无</li>';
  const v = $('#verify');
  v.className = 'verify' + (res.verify && res.verify.ok ? '' : ' bad');
  v.textContent = res.verify ? (res.verify.ok
    ? `✓ 路径校验通过：${res.verify.edges} 条边全部存在于图谱中，无环、末跳约束成立`
    : '✗ 校验未通过：' + (res.verify.problems || []).join('；')) : '';

  /* 步骤 */
  const st = $('#steps');
  st.innerHTML = (res.steps || []).map(s => {
    const d = s.detail || {};
    let extra = '';
    if (s.step === '查询解析' && d.head_name) extra = `→ 起点「${d.head_name}」，目标类型「${d.target_type}」，预算 ${d.max_hops} 跳`;
    else if (s.step === '路径搜索') extra = `${d.algo}，扩展 ${d.expanded} 个节点，${d.success ? '成功' : '失败'}`;
    else if (s.step === '反思-策略回退') extra = `BFS ${d.success ? '找到路径' : '仍无路径'}`;
    else if (s.step === '反思-放宽约束') extra = d.success ? `成功，${d.hops} 跳` : '仍无路径';
    else if (s.step === '路径校验') extra = d.ok ? '通过' : '不通过';
    else if (s.step === '生成解释') extra = `${d.chars} 字`;
    return `<li>${s.step}<span style="color:#8ea3c0"> · ${s.ms} ms</span>${extra ? ' — ' + extra : ''}</li>`;
  }).join('') || '<li class="empty">—</li>';
  const rf = $('#reflect');
  if (res.reflections && res.reflections.length) {
    rf.style.display = 'block';
    rf.innerHTML = '⚠ 反思触发：' + res.reflections.map(x => `<div>· ${x}</div>`).join('');
  } else { rf.style.display = 'none'; }

  /* 候选 & 解析 */
  const tb = $('#cands tbody');
  tb.innerHTML = (res.candidates || []).map(c =>
    `<tr><td>${c.answer}</td><td class="num">${c.hops}</td><td style="color:#8ea3c0">${c.path.join(' → ')}</td></tr>`
  ).join('') || '<tr><td colspan="3" class="empty">—</td></tr>';

  ORDER_HIT = (res.result && res.result.nodes) || [];
  drawOrder(res.order || []);

  const p = res.parsed || {};
  $('#parsed').innerHTML = p.head_name ? `
    <span>起点实体</span><span>${p.head_name}（${p.mentions[0].type}）</span>
    <span>目标类型</span><span>${p.target_type}</span>
    <span>末跳关系</span><span>${p.allow_last.join(', ') || '不限'}</span>
    <span>跳数预算</span><span>${p.max_hops}</span>
    <span>必经实体</span><span>${p.pivot ? p.pivot_name || p.pivot : '无'}</span>
    <span>命中关键词</span><span>${(p.keywords || []).join('、') || '默认'}</span>` :
    '<span class="empty">—</span>';
}

function nodeType(name) {
  if (!META) return '';
  const n = META.kg_nodes && META.kg_nodes.find(x => x.name === name);
  return n ? n.type : '';
}

/* ---------------- 算法对比 ---------------- */
let BENCH = null;
const LABEL = {
  bfs: 'BFS', dfs: 'DFS', ucs: 'UCS', greedy: '贪心最佳优先',
  astar_type: 'A*(手工类型启发)', astar_adm: 'A*(可采纳学习启发)', astar_uniform: 'A*(h≡0)',
  astar_default: 'A*(默认权重)', astar_lr: 'A*(学习启发)', astar_ga: 'A*(GA 优化启发)',
  wastar15: '加权 A*(w=1.6)', wastar_ga: '加权 A*(GA,w=1.6)', mcts: 'MCTS(UCT)', mcts_ga_h: 'MCTS(GA 启发)'
};
async function loadBench() {
  if (BENCH) return;
  BENCH = await api('/api/bench');
  const order = ['bfs', 'dfs', 'ucs', 'greedy', 'astar_uniform', 'astar_adm', 'astar_lr',
                 'astar_ga', 'wastar15', 'mcts'];
  const rows = order.filter(k => BENCH.bench[k]).map(k => {
    const s = BENCH.bench[k];
    const cls = s.hit_rate >= 0.99 ? 't-good' : (s.hit_rate >= 0.85 ? 't-warn' : 't-bad');
    return `<tr><td>${LABEL[k] || k}</td>
      <td class="num">${(s.success_rate * 100).toFixed(0)}%</td>
      <td class="num"><span class="tag ${cls}">${(s.hit_rate * 100).toFixed(0)}%</span></td>
      <td class="num">${s.avg_expanded}</td>
      <td class="num">${s.avg_hops}</td>
      <td class="num">${(s.optimal_rate * 100).toFixed(0)}%</td>
      <td class="num">${s.avg_time_ms}</td></tr>`;
  });
  $('#bench tbody').innerHTML = rows.join('');

  $('#grid tbody').innerHTML = (BENCH.grid || []).map(x =>
    `<tr><td class="num">${x.c}</td><td class="num">${(x.success_rate * 100).toFixed(0)}%</td>
     <td class="num">${(x.hit_rate * 100).toFixed(0)}%</td><td class="num">${x.avg_expanded}</td>
     <td class="num">${x.avg_hops}</td></tr>`).join('');
  drawBenchCharts();
}

function drawBenchCharts() {
  if (!BENCH) return;
  const keys = ['bfs', 'ucs', 'dfs', 'greedy', 'astar_adm', 'astar_lr', 'astar_ga', 'wastar15', 'mcts'];
  const shortLabel = { bfs: 'BFS', ucs: 'UCS', dfs: 'DFS', greedy: '贪心最佳优先',
    astar_adm: 'A*(可采纳)', astar_lr: 'A*(学习启发)', astar_ga: 'A*(GA优化)',
    wastar15: '加权A*(1.6)', mcts: 'MCTS(UCT)' };
  const labels = keys.map(k => shortLabel[k] || k);
  const vals = keys.map(k => BENCH.bench[k].avg_expanded);
  barChart($('#c-exp'), labels, vals, { unit: ' 节点', color: '#4da3ff', horizontal: true });

  groupedBar($('#c-trade'), ['BFS', 'UCS', 'DFS', '贪心', 'A*可采纳', 'A*学习', 'A*GA', '加权A*', 'MCTS'],
    keys.map(k => BENCH.bench[k].hit_rate * 100),
    keys.map(k => BENCH.bench[k].optimal_rate * 100));
}

function groupedBar(cv, labels, a, b) {
  const { ctx, w, h } = prep(cv);
  const padL = 34, padR = 14, padT = 22, padB = 62;
  const n = labels.length, group = (w - padL - padR) / n, bw = group * 0.30;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (h - padT - padB) * i / 4;
    ctx.strokeStyle = '#1f2f49'; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#5d718f'; ctx.textAlign = 'right';
    ctx.fillText((100 - 25 * i) + '%', padL - 5, y + 3);
  }
  labels.forEach((lb, i) => {
    const cx = padL + group * (i + 0.5);
    const ha = (a[i] / 100) * (h - padT - padB);
    const hb = (b[i] / 100) * (h - padT - padB);
    ctx.fillStyle = 'rgba(77,163,255,.85)';
    ctx.fillRect(cx - bw - 1, h - padB - ha, bw, ha);
    ctx.fillStyle = 'rgba(53,211,154,.85)';
    ctx.fillRect(cx + 1, h - padB - hb, bw, hb);
    ctx.save(); ctx.translate(cx, h - padB + 10); ctx.rotate(-Math.PI / 6);
    ctx.fillStyle = '#8ea3c0'; ctx.textAlign = 'right'; ctx.fillText(lb, 0, 0); ctx.restore();
  });
  ctx.fillStyle = 'rgba(77,163,255,.9)'; ctx.fillRect(padL, 6, 10, 4);
  ctx.fillStyle = '#8ea3c0'; ctx.textAlign = 'left'; ctx.fillText('命中率', padL + 14, 11);
  ctx.fillStyle = 'rgba(53,211,154,.9)'; ctx.fillRect(padL + 66, 6, 10, 4);
  ctx.fillStyle = '#8ea3c0'; ctx.fillText('最优率', padL + 80, 11);
}

/* ---------------- 参数进化 ---------------- */
let GADATA = null;
async function loadGA() {
  GADATA = await api('/api/ga');
  const h = GADATA.history;
  lineChart($('#c-ga'), [
    { name: '最优适应度', color: '#35d39a', data: h.map(d => d.best) },
    { name: '平均适应度', color: '#4da3ff', data: h.map(d => d.mean) }
  ], h.map(d => d.gen));
  $('#ga-note').textContent = `种群 ${GADATA.cfg.pop_size}，进化 ${GADATA.cfg.generations} 代；第 ${h[h.length - 1].gen} 代最优适应度 ${GADATA.fitness.toFixed(2)}，对应平均扩展节点 ${GADATA.detail.avg_expanded}、平均跳数 ${GADATA.detail.avg_hops}。`;
  const w = GADATA.weights, base = GADATA.baseline;
  const names = ['类型匹配', '末跳关系', '类型先验', '关系先验', '节点度', '跳数比'];
  const max = Math.max(...w.map(Math.abs), ...base.map(Math.abs), 1);
  $('#weights').innerHTML = w.map((v, i) => {
    const pct = Math.abs(v) / max * 50;
    const left = v >= 0 ? 50 : 50 - pct;
    return `<div class="w-row"><span>${names[i]}</span>
      <div class="w-bar"><i class="${v < 0 ? 'neg' : ''}" style="left:${left}%;width:${pct}%"></i></div>
      <b>${v.toFixed(2)}</b></div>`;
  }).join('');
  $('#ga-cmp').innerHTML = `
    <div><b>${GADATA.fitness.toFixed(2)}</b><em>进化后适应度</em></div>
    <div><b>${GADATA.detail.avg_expanded}</b><em>平均扩展节点</em></div>
    <div><b>${GADATA.detail.success_rate * 100}%</b><em>训练集成功率</em></div>`;
  $('#ga-hist tbody').innerHTML = h.filter((d, i) => i % Math.max(1, Math.floor(h.length / 10)) === 0 || i === h.length - 1)
    .map(d => `<tr><td class="num">${d.gen}</td><td class="num">${d.best.toFixed(2)}</td>
      <td class="num">${d.mean.toFixed(2)}</td><td class="num">${(d.best_success * 100).toFixed(0)}%</td>
      <td class="num">${d.best_expanded}</td><td class="num">${d.best_hops}</td></tr>`).join('');
}

/* ---------------- 模型评估 ---------------- */
let MODELS = null;
async function loadModels() {
  MODELS = await api('/api/models');
  const d = MODELS.dataset;
  $('#ds').textContent = `${d.train_samples}/${d.test_samples}`;
  $('#lr-auc').textContent = MODELS.metrics['逻辑回归'].auc.toFixed(3);
  $('#dt-acc').textContent = (MODELS.metrics['决策树 ID3'].accuracy * 100).toFixed(1) + '%';
  const absW = MODELS.lr_weights.map(Math.abs);
  const sumW = absW.reduce((x, y) => x + y, 0) || 1;
  const imp = MODELS.lr_weights.map((v, i) => ({
    name: MODELS.dataset.features[i] + (v < 0 ? '(-)' : ''), v: Math.abs(v) / sumW * 100
  }));
  barChart($('#c-imp'), imp.map(x => x.name), imp.map(x => +x.v.toFixed(1)),
    { unit: '%', color: '#b48bff', horizontal: true });
  const cm = (name) => {
    const m = MODELS.metrics[name]; const c = m.confusion;
    return `<div class="cm"><h4>${name}</h4><table>
      <tr><th>实际＼预测</th><th>正</th><th>负</th></tr>
      <tr><th>真实正</th><td class="pos">${c.tp}</td><td class="err">${c.fn}</td></tr>
      <tr><th>真实负</th><td class="err">${c.fp}</td><td class="neg">${c.tn}</td></tr>
      </table><div style="margin-top:6px;color:#8ea3c0">P ${m.precision} · R ${m.recall} · F1 ${m.f1} · AUC ${m.auc}</div></div>`;
  };
  $('#cm').innerHTML = cm('逻辑回归') + cm('决策树 ID3');
  $('#rules').innerHTML = MODELS.dt_rules.map(r =>
    `<li><code>IF ${r[0]}</code> → P(在路径上)=<span class="rule-p">${r[1]}</span> <span style="color:#5d718f">(n=${r[2]})</span></li>`
  ).join('');
}

function drawOrder(order) {
  const box = $('#trace');
  if (!box) return;
  if (!order.length) { box.innerHTML = '<span class="empty">无扩展记录</span>'; return; }
  const hitIds = new Set(ORDER_HIT);
  const MAX = 26;
  const shown = order.slice(0, MAX);
  const html = shown.map((o, i) =>
    `<i class="${hitIds.has(o.id) ? 'hit' : ''}" style="border-left:3px solid ${TYPE_COLOR[o.type] || '#4da3ff'}">
      <b>${i + 1}</b>${o.name}</i>`).join('');
  box.innerHTML = html + (order.length > MAX
    ? `<i style="border-left:3px solid #3f5573;color:#5d718f">… 其余 ${order.length - MAX} 个</i>` : '');
}

/* ---------------- 极简图表 ---------------- */
function prep(cv, height) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 520;
  const h = height || cv.height || 240;
  cv.width = w * dpr; cv.height = h * dpr;
  cv.style.height = h + 'px';
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px "Microsoft YaHei UI", sans-serif';
  return { ctx, w, h };
}

function barChart(cv, labels, values, opt = {}) {
  if (!cv) return;
  const { ctx, w, h } = prep(cv);
  const padL = opt.horizontal ? 92 : 40, padR = 16, padT = 14, padB = 46;
  const max = Math.max(...values) * 1.15 || 1;
  ctx.strokeStyle = '#1f2f49'; ctx.fillStyle = '#5d718f';
  if (opt.horizontal) {
    const bh = Math.min(22, (h - padT - padB) / labels.length - 8);
    labels.forEach((lb, i) => {
      const y = padT + i * ((h - padT - padB) / labels.length);
      ctx.fillStyle = '#8ea3c0'; ctx.textAlign = 'right';
      ctx.fillText(lb, padL - 8, y + bh / 2 + 4);
      const bw = (values[i] / max) * (w - padL - padR);
      const g = ctx.createLinearGradient(padL, 0, padL + bw, 0);
      g.addColorStop(0, opt.color || '#b48bff'); g.addColorStop(1, '#7a5bd8');
      ctx.fillStyle = g; ctx.fillRect(padL, y, bw, bh);
      ctx.fillStyle = '#c8daf1'; ctx.textAlign = 'left';
      ctx.fillText(values[i] + (opt.unit || ''), padL + bw + 6, y + bh / 2 + 4);
    });
    return;
  }
  const n = labels.length, bw = (w - padL - padR) / n * 0.62;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (h - padT - padB) * i / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#5d718f'; ctx.textAlign = 'right';
    ctx.fillText((max * (1 - i / 4)).toFixed(0), padL - 6, y + 3);
  }
  labels.forEach((lb, i) => {
    const cx = padL + (w - padL - padR) * (i + 0.5) / n;
    const bh = (values[i] / max) * (h - padT - padB);
    const g = ctx.createLinearGradient(0, h - padB - bh, 0, h - padB);
    g.addColorStop(0, opt.color || '#4da3ff'); g.addColorStop(1, 'rgba(77,163,255,.18)');
    ctx.fillStyle = g;
    ctx.fillRect(cx - bw / 2, h - padB - bh, bw, bh);
    ctx.fillStyle = '#c8daf1'; ctx.textAlign = 'center';
    ctx.fillText(values[i], cx, h - padB - bh - 5);
    ctx.save(); ctx.translate(cx, h - padB + 12); ctx.rotate(-Math.PI / 9);
    ctx.fillStyle = '#8ea3c0'; ctx.textAlign = 'right'; ctx.fillText(lb, 0, 0); ctx.restore();
  });
  ctx.strokeStyle = '#2b3f5e'; ctx.beginPath(); ctx.moveTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();
}

function lineChart(cv, series, xs) {
  if (!cv) return;
  const { ctx, w, h } = prep(cv);
  const padL = 46, padR = 18, padT = 16, padB = 34;
  const all = series.flatMap(s => s.data);
  const max = Math.max(...all), min = Math.min(...all);
  const span = (max - min) || 1;
  const X = i => padL + (w - padL - padR) * i / Math.max(1, xs.length - 1);
  const Y = v => padT + (h - padT - padB) * (1 - (v - min) / span);
  for (let i = 0; i <= 4; i++) {
    const y = padT + (h - padT - padB) * i / 4;
    ctx.strokeStyle = '#1f2f49'; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#5d718f'; ctx.textAlign = 'right';
    ctx.fillText((max - span * i / 4).toFixed(1), padL - 6, y + 3);
  }
  series.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
    s.data.forEach((v, i) => i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)));
    ctx.stroke();
    ctx.fillStyle = s.color; ctx.textAlign = 'left';
  });
  // 图例
  let lx = padL;
  series.forEach(s => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, h - 14, 10, 3);
    ctx.fillStyle = '#8ea3c0'; ctx.fillText(s.name, lx + 14, h - 8);
    lx += ctx.measureText(s.name).width + 44;
  });
  ctx.fillStyle = '#5d718f'; ctx.textAlign = 'right';
  ctx.fillText('代数 ' + xs[xs.length - 1], w - padR, padT - 4);
}

function scatterChart(cv, pts) {
  if (!cv) return;
  const { ctx, w, h } = prep(cv);
  const padL = 46, padR = 18, padT = 16, padB = 40;
  const maxX = Math.max(...pts.map(p => p.x)) * 1.15;
  const X = v => padL + (w - padL - padR) * v / maxX;
  const Y = v => padT + (h - padT - padB) * (1 - (v - 40) / 65);
  for (let i = 0; i <= 4; i++) {
    const y = padT + (h - padT - padB) * i / 4;
    ctx.strokeStyle = '#1f2f49'; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#5d718f'; ctx.textAlign = 'right';
    ctx.fillText((40 + 65 * (1 - i / 4)).toFixed(0) + '%', padL - 6, y + 3);
  }
  ctx.fillStyle = '#5d718f'; ctx.textAlign = 'center';
  ctx.fillText('平均扩展节点数 →', (padL + w - padR) / 2, h - 12);
  pts.forEach(p => {
    const good = p.y >= 99.9;
    ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), 5, 0, Math.PI * 2);
    ctx.fillStyle = good ? 'rgba(53,211,154,.85)' : 'rgba(255,184,77,.85)';
    ctx.fill();
    ctx.fillStyle = '#8ea3c0'; ctx.textAlign = 'left';
    ctx.fillText(p.label, X(p.x) + 7, Y(p.y) + 4);
  });
  ctx.strokeStyle = '#2b3f5e'; ctx.beginPath(); ctx.moveTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();
}

function redrawAll() {
  if (BENCH) drawBenchCharts();
}

/* ---------------- 启动 ---------------- */
(async function init() {
  try {
    await loadMeta();
    const qp = new URLSearchParams(location.search);
    if (qp.get('q')) {
      $('#question').value = qp.get('q');
      const st = qp.get('strategy');
      if (st) {
        const btn = document.querySelector(`#strategy button[data-v="${st}"]`);
        if (btn) btn.click();
      }
      if (qp.get('hops')) { $('#hops').value = qp.get('hops'); $('#hops-val').textContent = qp.get('hops'); }
    }
    const want = qp.get('tab');
    if (want) {
      const t = document.querySelector(`.tab[data-tab="${want}"]`);
      if (t) t.click();
    }
    const kg = await api('/api/kg');
    META.kg_nodes = kg.nodes;
    await run();
  } catch (e) {
    $('#answer').textContent = '初始化失败：' + e.message;
  }
})();

window.addEventListener('resize', () => { if (BENCH) drawBenchCharts(); });
