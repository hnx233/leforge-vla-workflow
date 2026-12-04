const state = { data: null, sort: { key: 'started_at', dir: 'desc' } };

const el = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmt = (v, digits = 2, suffix = '') => (v === null || v === undefined ? '—' : `${Number(v).toFixed(digits)}${suffix}`);
const pct = (v) => (v === null || v === undefined ? '—' : `${Number(v).toFixed(0)}%`);
const shortName = (name) => (name && name.length > 20 ? `${name.slice(0, 19)}…` : name || '未命名');

function kpi(label, value, tone = '') {
  return `<div class="kpi ${tone}"><div class="label">${esc(label)}</div><div class="value">${value}</div></div>`;
}

function renderKpis(data) {
  const best = data.best_open_loop;
  el('#kpis').innerHTML = [
    kpi('训练任务', data.runs),
    kpi('权重副本', data.imported),
    kpi('失败', data.failed, data.failed ? 'bad' : ''),
    kpi('完成普通评估', data.evaluated),
    kpi('完成仿真评估', data.simulated),
    kpi('最佳开环 MAE', best ? `${best.mae.toFixed(2)}<small>°</small>` : '—', 'good'),
    kpi('最佳闭环成功率', data.best_success_rate === null ? '—' : `${data.best_success_rate.toFixed(0)}<small>%</small>`),
  ].join('');
}

function renderInsights(items) {
  if (!items.length) {
    el('#insights').innerHTML = '';
    return;
  }
  el('#insights').innerHTML = items
    .map((it) => `<div class="insight ${esc(it.tone)}"><b>${esc(it.title)}</b><p>${esc(it.body)}</p></div>`)
    .join('');
}

function sortRuns(runs) {
  const { key, dir } = state.sort;
  const factor = dir === 'asc' ? 1 : -1;
  return [...runs].sort((a, b) => {
    const pick = (r) => {
      if (key === 'action_mae') return r.validation.action_mae;
      if (key === 'success_rate') return r.sim.success_rate;
      return r[key];
    };
    const av = pick(a);
    const bv = pick(b);
    if (av === null || av === undefined) return 1;
    if (bv === null || bv === undefined) return -1;
    if (typeof av === 'string') return av.localeCompare(bv) * factor;
    return (av - bv) * factor;
  });
}

function renderTable(runs) {
  const tbody = el('#runs tbody');
  tbody.innerHTML = sortRuns(runs)
    .map((r) => {
      const stateCls = r.state === 'done' ? 'done' : r.state === 'failed' ? 'failed' : 'running';
      const mae = r.validation.action_mae;
      const maeTxt = mae === null ? '—' : `${mae.toFixed(2)}°`;
      const simTxt = r.sim.n_episodes ? `${r.sim.success_rate.toFixed(0)}% (${r.sim.n_success}/${r.sim.n_episodes})` : '—';
      const stepTxt = r.kind === 'imported' ? '—' : `${r.current_step}/${r.steps}`;
      const durTxt = r.kind === 'imported' ? '权重副本' : (r.duration_min === null ? '—' : `${r.duration_min.toFixed(0)} min`);
      return `<tr data-id="${esc(r.id)}">
        <td class="name" title="${esc(r.name)}">${esc(r.name)}</td>
        <td>${esc(r.policy)}</td>
        <td>${esc(r.runner)}</td>
        <td>${stepTxt}</td>
        <td>${fmt(r.final_loss, 3)}</td>
        <td>${durTxt}</td>
        <td>${maeTxt}</td>
        <td>${simTxt}</td>
        <td><span class="pill ${stateCls}">${esc(r.state)}</span></td>
      </tr>`;
    })
    .join('');
  tbody.querySelectorAll('tr').forEach((tr) => {
    tr.addEventListener('click', () => openDrawer(tr.dataset.id));
  });
}

function renderFailures(runs) {
  const failed = runs.filter((r) => r.state === 'failed');
  if (!failed.length) {
    el('#failures').innerHTML = '<p class="hint">暂无失败任务。</p>';
    return;
  }
  el('#failures').innerHTML = failed
    .map((r) => {
      const d = r.diagnosis;
      if (!d) {
        return `<div class="fail"><div class="fail-head"><span class="fail-title">${esc(r.name)}</span>
          <span class="pill failed">未识别</span></div>
          <p class="fail-detail">日志尾部没有命中已知规则，请打开任务详情查看原始日志。</p></div>`;
      }
      return `<div class="fail">
        <div class="fail-head">
          <span class="fail-title">${esc(d.title)}</span>
          <span class="pill failed">${esc(r.name)}</span>
        </div>
        <p class="fail-detail">${esc(d.detail)}</p>
        <pre class="fail-evidence">${esc(d.evidence)}</pre>
        <p class="fail-fix">修法：${esc(d.fix)}</p>
      </div>`;
    })
    .join('');
}

function renderScatter(runs) {
  const pts = runs.filter((r) => r.validation.action_mae !== null && r.sim.n_episodes);
  const host = el('#scatter');
  if (pts.length < 1) {
    host.innerHTML = '<p class="hint">还没有同时完成普通评估和仿真评估的任务，两张表都跑完才会出现在这里。</p>';
    return;
  }
  const W = 900, H = 340, P = { l: 56, r: 24, t: 20, b: 44 };
  const xs = pts.map((p) => p.validation.action_mae);
  const xMin = Math.min(...xs) * 0.9, xMax = Math.max(...xs) * 1.1 || 1;
  const yTop = Math.max(...pts.map((p) => (p.sim.success_ci95 ? p.sim.success_ci95[1] : p.sim.success_rate || 0)));
  const yMax = Math.max(100, yTop * 1.05);
  const sx = (v) => P.l + ((v - xMin) / (xMax - xMin || 1)) * (W - P.l - P.r);
  const sy = (v) => H - P.b - (v / yMax) * (H - P.t - P.b);

  const xTicks = 5, yTicks = 4;
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  for (let i = 0; i <= yTicks; i++) {
    const v = (yMax / yTicks) * i;
    const y = sy(v);
    svg += `<line class="axis" x1="${P.l}" y1="${y}" x2="${W - P.r}" y2="${y}" stroke-dasharray="3 5"/>`;
    svg += `<text class="tick" x="${P.l - 10}" y="${y + 4}" text-anchor="end">${v.toFixed(0)}%</text>`;
  }
  for (let i = 0; i <= xTicks; i++) {
    const v = xMin + ((xMax - xMin) / xTicks) * i;
    const x = sx(v);
    svg += `<text class="tick" x="${x}" y="${H - P.b + 18}" text-anchor="middle">${v.toFixed(1)}°</text>`;
  }
  svg += `<text class="label" x="${(P.l + W - P.r) / 2}" y="${H - 6}" text-anchor="middle">离线动作误差（越低越好）</text>`;
  svg += `<text class="label" x="14" y="${P.t + 6}" transform="rotate(-90 14 ${P.t + 6})" text-anchor="end">仿真成功率</text>`;

  pts.forEach((p) => {
    const r = 6 + Math.min(10, ((p.steps || 0) / 10000) * 10);
    const cx = sx(p.validation.action_mae);
    const cy = sy(p.sim.success_rate || 0);
    const tone = (p.sim.success_rate || 0) > 0 ? '#3ddc97' : '#ff6b81';
    const ci = p.sim.success_ci95;
    if (ci) {
      const yLo = sy(ci[0]), yHi = sy(ci[1]);
      svg += `<line x1="${cx}" y1="${yLo}" x2="${cx}" y2="${yHi}" stroke="${tone}" stroke-opacity="0.55" stroke-width="1.5"/>`;
      svg += `<line x1="${cx - 5}" y1="${yLo}" x2="${cx + 5}" y2="${yLo}" stroke="${tone}" stroke-opacity="0.55"/>`;
      svg += `<line x1="${cx - 5}" y1="${yHi}" x2="${cx + 5}" y2="${yHi}" stroke="${tone}" stroke-opacity="0.55"/>`;
    }
    svg += `<circle class="dot" data-id="${esc(p.source_run_id)}" cx="${cx}" cy="${cy}" r="${r}" fill="${tone}" fill-opacity="0.75" stroke="${tone}"><title>${esc(p.name)} · 成功 ${p.sim.n_success}/${p.sim.n_episodes} · 95% CI ${ci ? `${ci[0].toFixed(1)}%–${ci[1].toFixed(1)}%` : '—'}</title></circle>`;
    svg += `<text class="dot-label" x="${cx + r + 6}" y="${cy + 4}">${esc(shortName(p.name))} · ${(p.sim.success_rate || 0).toFixed(0)}%</text>`;
  });
  svg += '</svg>';
  host.innerHTML = svg;
  host.querySelectorAll('circle.dot').forEach((c) => c.addEventListener('click', () => openDrawer(c.dataset.id)));
}

function renderDrawer(run) {
  const v = run.validation, s = run.sim;
  const joints = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
  const maxMae = Math.max(1, ...v.per_joint_mae);
  const bars = v.per_joint_mae.length
    ? `<div class="bars">${v.per_joint_mae
        .map((m, i) => `<div class="bar-row"><span>${esc(joints[i] || `j${i}`)}</span>
          <span class="bar"><span style="width:${(m / maxMae) * 100}%"></span></span>
          <span>${m.toFixed(1)}°</span></div>`)
        .join('')}</div>`
    : '<p class="hint">未做普通评估</p>';

  const flags = run.command?.flags || {};
  const flagRows = Object.entries(flags)
    .map(([k, val]) => `<dt>${esc(k)}</dt><dd>${esc(val)}</dd>`)
    .join('');

  const diag = run.diagnosis
    ? `<div class="section-title">失败归因</div>
       <p><b>${esc(run.diagnosis.title)}</b></p>
       <p class="hint">${esc(run.diagnosis.detail)}</p>
       <pre class="fail-evidence">${esc(run.diagnosis.evidence)}</pre>
       <p class="fail-fix">修法：${esc(run.diagnosis.fix)}</p>`
    : '';

  el('#drawer-title').textContent = run.name;
  el('#drawer-body').innerHTML = `
    <dl class="kv">
      <dt>状态</dt><dd>${esc(run.state)}（exit ${esc(run.exit_code)}）</dd>
      <dt>策略 / 数据集</dt><dd>${esc(run.policy)} · ${esc(run.dataset || '—')}</dd>
      <dt>机器</dt><dd>${esc(run.runner)}${run.throughput ? ` · ${run.throughput} step/s` : ''}</dd>
      <dt>步数 / batch</dt><dd>${run.current_step} / ${run.steps} · batch ${run.batch_size} · workers ${run.num_workers}</dd>
      <dt>混合精度 / 增广</dt><dd>${run.use_amp ? 'AMP' : 'fp32'} · ${run.augmentation ? '图像增广开' : '图像增广关'}</dd>
      <dt>基础模型</dt><dd>${esc(run.pretrained || '从零训练')}</dd>
      <dt>时长</dt><dd>${run.duration_min === null ? '—' : `${run.duration_min.toFixed(1)} min`}</dd>
      <dt>checkpoint 数</dt><dd>${run.checkpoint_count}</dd>
      <dt>错误信息</dt><dd>${esc(run.error_message || '—')}</dd>
    </dl>
    ${diag}
    <div class="section-title">普通评估</div>
    <dl class="kv">
      <dt>avg_loss</dt><dd>${fmt(v.avg_loss, 3)}</dd>
      <dt>动作 MAE</dt><dd>${fmt(v.action_mae, 2, '°')}</dd>
      <dt>相对朴素基线</dt><dd>${v.mae_vs_naive === null ? '—' : v.mae_vs_naive.toFixed(3) + '（越低越接近完美）'}</dd>
      <dt>视觉 / 语言敏感性</dt><dd>${fmt(v.vision_sensitivity, 2)} / ${fmt(v.language_sensitivity, 2)}</dd>
      <dt>左右平移方向一致</dt><dd>${v.shift_sign_agreement === null ? '—' : (v.shift_sign_agreement * 100).toFixed(0) + '%'}</dd>
    </dl>
    ${bars}
    <div class="section-title">仿真评估</div>
    <dl class="kv">
      <dt>成功率</dt><dd>${pct(s.success_rate)}（${s.n_success}/${s.n_episodes}）${
        s.success_ci95 ? ` · 95% CI ${s.success_ci95[0].toFixed(1)}%–${s.success_ci95[1].toFixed(1)}%` : ''
      }</dd>
      <dt>最大抬升</dt><dd>${fmt(s.max_lift_m === null ? null : s.max_lift_m * 100, 1, ' cm')}</dd>
      <dt>夹爪-球最小距离</dt><dd>${fmt(s.min_gripper_ball_m === null ? null : s.min_gripper_ball_m * 100, 1, ' cm')}</dd>
      <dt>接触步数</dt><dd>${fmt(s.contact_steps, 1)}</dd>
    </dl>
    ${run.command.command ? `<div class="section-title">实际执行命令</div><code class="block">${esc(run.command.command)}</code>` : ''}
    ${flagRows ? `<div class="section-title">关键参数</div><dl class="kv">${flagRows}</dl>` : ''}
  `;
  el('#drawer').classList.add('open');
}

function openDrawer(id) {
  const run = state.data.items.find((r) => r.id === id);
  if (run) renderDrawer(run);
}

async function load() {
  const res = await fetch('/api/overview');
  const data = await res.json();
  state.data = data;
  el('#data-dir').textContent = data.data_dir;
  renderKpis(data);
  renderInsights(data.insights || []);
  renderTable(data.items);
  renderFailures(data.items);
  renderScatter(data.models || []);
}

document.addEventListener('DOMContentLoaded', () => {
  load();
  el('#refresh').addEventListener('click', load);
  el('#drawer-close').addEventListener('click', () => el('#drawer').classList.remove('open'));
  document.querySelectorAll('th[data-sort]').forEach((th) => {
    th.addEventListener('click', () => {
      const key = th.dataset.sort;
      state.sort = { key, dir: state.sort.key === key && state.sort.dir === 'desc' ? 'asc' : 'desc' };
      renderTable(state.data.items);
    });
  });
});
