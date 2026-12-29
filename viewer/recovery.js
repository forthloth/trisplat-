import { Box, ChevronDown, Layers, Scan, ZoomIn, ZoomOut, createElement } from 'lucide';
import { createZoom } from './photo.js';
import { delta, table } from './results.js';

const side = 224;
const classes = [
  ['可靠', '#16b894', '原始渲染达到颜色与覆盖标准'],
  ['深度冲突', '#ef4d50', '至少两张原图支持，匹配深度与渲染深度冲突'],
  ['可恢复候选', '#f8b51c', '至少两张原图支持，覆盖不足或无深度冲突'],
  ['证据不足', '#6e6bec', '可靠匹配不足两张，不能判定从未拍到'],
];
const count = n => n.toLocaleString('zh-CN');
const pct = (n, d) => d ? `${(n * 100 / d).toFixed(1)}%` : '无样本';
const fraction = (n, d) => `<span title="${count(n)} / ${count(d)}">${pct(n, d)}</span>`;
const icon = glyph => createElement(glyph).outerHTML;
const tool = (id, glyph, label) =>
  `<button class="icon" id="rec-${id}" title="${label}" aria-label="${label}">${icon(glyph)}</button>`;
const actions = method => ({
  wide: '保留原 6 张输入作为锚帧，按 12 张输入重算辅助视角。',
  coverage: '依据输入相机中心和朝向选择 6 张锚帧，并重算辅助视角。',
  anchorcolor: '固定原有几何，仅用基线的 6 张锚帧调整高斯颜色。',
  color: '固定原有几何，用 12 张原图调整高斯颜色。',
  combined: '按相机覆盖选锚帧重建，再用 12 张原图调整高斯颜色。',
  widecolor: '用原 6 张输入作锚帧重建，再用 12 张原图调整高斯颜色。',
}[method]);
const badge = i => `<i class="rec-swatch" style="background:${classes[i][1]}"></i>${classes[i][0]}`;
const select = (name, label, options, chosen) =>
  `<label class="select-model"><select id="rec-${name}" aria-label="${label}">
    ${options.map(([id, text]) => `<option value="${id}" ${id === chosen ? 'selected' : ''}>${text}</option>`).join('')}
  </select>${icon(ChevronDown)}</label>`;
const link = (scene, frame, method) => `#recovery/${scene.id}/${frame.index}/${method}`;
const marker = '<span class="rec-pin" aria-hidden="true"></span>';
const total = (rows, get) => rows.reduce((acc, r) => acc + get(r), 0);
const mean = (rows, get) => total(rows, get) / rows.length;
const bad = f => f.supported + f.counts[3];

function frameView(scene, frame, method) {
  const image = key => `study/${scene.id}-${frame.index}-${key}.webp`;
  const { base, [method]: after } = frame.runs;
  const detail = r => `<strong>${r.psnr.toFixed(2)} dB</strong>
    <small>SSIM ${r.ssim.toFixed(3)} · LPIPS ${r.lpips.toFixed(3)}</small>`;
  const panes = [
    ['基线分区', 'gt', `<strong>${pct(frame.supported, bad(frame))} 有原图支持</strong>
      <small>${count(frame.supported)} / ${count(bad(frame))} 个问题像素</small>`],
    ['恢复前', 'mvsplat_cap6_12', detail(base)],
    ['恢复后', `rec_${method}_12`, detail(after)],
    ['GT 实拍', 'gt', `<strong>测试帧 ${frame.index}</strong><small>仅用于诊断与评估</small>`],
  ];
  return `<div class="rec-views">${panes.map(([title, key, caption], i) => `
    <figure><figcaption>${title} ${i === 0 ? '<small id="rec-marked" aria-live="polite"></small>' :
      i === 2 ? delta(after.psnr - base.psnr) : ''}</figcaption>
      <div class="rec-pane" tabindex="0" role="button" aria-label="${title}，选取像素查看原图匹配" title="点选像素查看原图匹配">
        <div class="rec-layer"><img src="${image(key)}" draggable="false" alt="${title} 帧 ${frame.index}">
          <canvas width="${side}" height="${side}" aria-hidden="true"></canvas>${marker}</div>
      </div>${caption}
    </figure>`).join('')}</div>
    <div class="rec-legend">${classes.map(([, , help], i) => `
      <button data-class="${i}" title="${help}" aria-pressed="true">${badge(i)}
        <b>${pct(frame.counts[i], side * side)}</b></button>`).join('')}</div>`;
}

function outcomes(report, scene, frame, method) {
  const frames = report.scenes.flatMap(s => s.frames);
  const supported = total(frames, f => f.supported);
  const holes = total(frames, f => f.holes.supported);
  const otherHoles = total(frames, f => f.holes.nonAnchor);
  const reliable = total(frames, f => f.counts[0]);
  const nonAnchor = total(frames, f => f.nonAnchorOnly);
  const problems = total(frames, bad);
  const wrong = total(frames, f => f.wrong);
  const counts = (n, d) => `${count(n)} / ${count(d)} (${pct(n, d)})`;
  const conditionRows = Object.entries(report.methods).map(([m, label]) => {
    const runs = frames.map(f => f.runs[m]);
    const score = key => mean(runs, r => r[key]);
    const rate = (key, den) => m === 'base' ? '基准' : fraction(total(runs, r => r[key]), den);
    return [m === 'base' ? label : `<a href="${link(scene, frame, m)}" aria-current="${m === method}">${label}</a>`,
      score('psnr').toFixed(2), delta(score('psnr') - mean(frames, f => f.runs.base.psnr)),
      score('ssim').toFixed(3), score('lpips').toFixed(3), rate('fixed', supported), rate('fixedConsistent', supported),
      rate('broken', reliable), rate('nonAnchorFixed', nonAnchor)];
  });
  const coverageRows = Object.entries(report.methods).map(([m, label]) => {
    const sum = key => total(frames, f => f.runs[m][key]);
    return [label, count(sum('holes')), m === 'base' ? '基准' : count(sum('newHoles')),
      ...['holeFixed', 'holeGood', 'holeConsistent'].map(k => m === 'base' ? '基准' : fraction(sum(k), holes))];
  });
  const sensitivity = frames[0].holeSensitivity.map(([alpha], i) => {
    const sum = column => total(frames, f => f.holeSensitivity[i][column]);
    const pixels = sum(1);
    return [`α &lt; ${alpha}`, count(pixels), ...[2, 3, 4].map(column => fraction(sum(column), pixels))];
  });
  const sceneRows = report.scenes.map(s => {
    const seen = total(s.frames, f => f.supported);
    const avg = m => mean(s.frames, f => f.runs[m].psnr);
    return [`<a href="${link(s, s.frames[scene.frames.indexOf(frame)], method)}" aria-current="${s.id === scene.id}">${s.name}</a>`,
      fraction(seen, total(s.frames, bad)), fraction(total(s.frames, f => f.nonAnchorOnly), seen),
      counts(total(s.frames, f => f.holes.supported), total(s.frames, f => f.holes.total)),
      fraction(total(s.frames, f => f.runs[method].fixed), seen),
      fraction(total(s.frames, f => f.runs[method].broken), total(s.frames, f => f.counts[0])),
      avg('base').toFixed(2), avg(method).toFixed(2), delta(avg(method) - avg('base'))];
  });
  return `<h2>各组对照 <small>${report.scenes.length} 个场景 · ${frames.length} 个测试视角</small></h2>
    <p>原始问题像素中，至少两张原图支持 ${counts(supported, problems)}。
    负对照将输入相机循环错开 6 位，仍通过匹配的有 ${count(wrong)} / ${count(problems)} 个（${(100 * wrong / problems).toFixed(3)}%）。
    仅看覆盖不足的像素，原图支持 ${counts(holes, total(frames, f => f.holes.total))}。</p>
    ${table(['实验条件', 'PSNR ↑', '变化 dB', 'SSIM ↑', 'LPIPS ↓', '恢复率 ↑', '含深度检查 ↑', '可靠区退化 ↓', '仅非锚帧恢复 ↑'], conditionRows)}
    <p>恢复率以有原图支持的问题像素为分母，含深度检查一列还要求恢复后的深度与匹配估计一致。退化率以原可靠像素为分母。最后一列单独统计仅非锚帧支持的 ${count(nonAnchor)} 个问题像素。</p>
    <h2>低覆盖区域 <small>累积不透明度低于 0.9</small></h2>
    ${table(['实验条件', '低覆盖像素总数', '新增低覆盖', '覆盖恢复 ↑', '同时颜色达标 ↑', '再通过深度检查 ↑'], coverageRows)}
    <p>后三列以原本覆盖不足且有原图支持的 ${count(holes)} 个像素为分母。仅在基线非锚帧中找到匹配的低覆盖像素中，当前方法有
    ${counts(total(frames, f => f.runs[method].nonAnchorHoleGood), otherHoles)} 同时达到覆盖与颜色标准。改善覆盖不代表几何正确。</p>
    <details><summary>低覆盖阈值敏感性</summary>
      ${table(['基线不透明度', '低覆盖像素', '至少 1 帧支持', '至少 2 帧支持', '至少 3 帧支持'], sensitivity)}
    </details>
    <h2>分场景对照 <small>${report.methods[method]} · 每场景 3 帧</small></h2>
    ${table(['场景', '问题区有支持', '其中仅非锚帧支持', '低覆盖有支持 / 总数', '恢复率', '可靠区退化', '原始 dB', '恢复后 dB', '变化 dB'], sceneRows)}
    <p>锚帧按原始基线定义。比例合并像素数计算，图像分数按帧平均。<a href="recovery/frames.csv" download>下载逐帧数据 CSV</a></p>`;
}

function frameStats(scene, f, method) {
  const { base, [method]: after } = f.runs;
  const error = n => n == null ? '无样本' : n.toFixed(2);
  const anchors = m => scene.anchors[m].map(n =>
    `<a href="#${scene.id}/dense/photo/${scene.inputs.indexOf(n)}">${n}</a>`).join(' · ');
  const rows = classes.map(([, , help], i) => [badge(i), count(f.counts[i]),
    error(base.mae[i]), error(after.mae[i]),
    fraction(i === 0 ? f.counts[0] - after.broken : after.fixedByClass[i], f.counts[i]), help]);
  return `<h2>本帧分区 <small>基线掩码 · RGB 平均绝对误差 0–255</small></h2>
    ${table(['区域', '像素', '恢复前 MAE', '恢复后 MAE', '恢复后达标', '基线判据'], rows)}
    <p>有原图支持的 ${count(f.supported)} 个问题像素中，${count(f.nonAnchorOnly)} 个只在非锚帧中找到匹配。
      覆盖不足的 ${count(f.holes.total)} 个像素中，${count(f.holes.supported)} 个有原图支持，其中 ${count(after.holeFixed)} 个恢复覆盖，${count(after.holeGood)} 个同时通过颜色与覆盖检查。</p>
    <div class="study-line"><span>基线锚帧　${anchors('base')}</span><span>本组锚帧　${anchors(method)}</span></div>`;
}

function position(pin, x, y) {
  pin.style.left = `${100 * (x + .5) / side}%`;
  pin.style.top = `${100 * (y + .5) / side}%`;
}

function evidence(root, scene, bytes, x, y, passBit) {
  const index = 8 * (x + side * y);
  const category = bytes[index] & 3, matches = bytes[index + 1] & 127;
  const pass = bytes[index] & passBit;
  const status = category ? (pass ? '恢复后达标' : '恢复后未达标') : (pass ? '保持达标' : '恢复后退化');
  for (const pin of root.querySelectorAll('.rec-layer .rec-pin')) position(pin, x, y);
  root.querySelector('.rec-point').innerHTML = `
    <div class="rec-location"><strong>${badge(category)}</strong><code>x ${x}　y ${y}</code>
      <span>${matches} / ${scene.inputs.length} 张匹配</span>${bytes[index + 1] & 128 ? '<small>基线覆盖不足</small>' : ''}
      <small>${status}</small></div>
    ${[index + 2, index + 5].map(i => {
      const slot = bytes[i];
      if (slot === 255) return '';
      const n = scene.inputs[slot];
      return `<a class="rec-match" href="#${scene.id}/dense/photo/${slot}" title="打开原始输入帧 ${n}">
        <div><img src="data/${scene.id}-${n}.webp" alt="原始输入帧 ${n}">${marker}</div>
        <span>帧 ${n}<small>${scene.anchors.base.includes(n) ? '基线锚帧' : '非锚帧'}</small></span>
      </a>`;
    }).join('') || '<span>未找到可靠匹配</span>'}`;
  root.querySelectorAll('.rec-match .rec-pin').forEach((pin, i) =>
    position(pin, bytes[index + 3 + 3 * i], bytes[index + 4 + 3 * i]));
}

async function inspect(root, scene, frame, passBit) {
  const find = id => root.querySelector(`#rec-${id}`);
  const grid = root.querySelector('.rec-views');
  const layers = [...grid.querySelectorAll('.rec-layer')];
  const controls = createZoom(grid, scale => {
    find('scale').textContent = `${+scale.toFixed(1)}×`;
    find('in').disabled = scale >= 8;
    find('out').disabled = scale <= 1;
    grid.style.setProperty('--pin-scale', 1 / scale);
  });
  find('in').onclick = () => controls.zoom(1.5);
  find('out').onclick = () => controls.zoom(1 / 1.5);
  find('reset').onclick = controls.reset;
  // The shared photo controller uses the active pane's bounds for all four transforms.
  const active = event => {
    const pane = event.target.closest('.rec-pane');
    if (pane) controls.set(pane, layers);
  };
  for (const type of ['pointerdown', 'wheel', 'dblclick']) grid.addEventListener(type, active, true);
  controls.set(layers[0].parentNode, layers);
  let bytes;
  try {
    const request = await fetch(`recovery/${scene.id}-${frame.index}.bin`);
    if (!request.ok) throw new Error(request.statusText);
    bytes = new Uint8Array(await request.arrayBuffer());
    if (bytes.length !== side * side * 8) throw new Error('Invalid diagnostic mask');
  } catch {
    root.querySelector('.rec-point').textContent = '分区与匹配数据读取失败，请刷新页面';
    return;
  }
  if (!root.isConnected) return;
  const channels = classes.map(([, hex]) => hex.slice(1).match(/../g).map(s => parseInt(s, 16)));
  const visible = classes.map(() => true);
  const mask = new ImageData(side, side);
  let holes = false;
  function paint() {
    let marked = 0;
    const filter = find('filter').value;
    for (let i = 0; i < side * side; ++i) {
      const c = bytes[i * 8] & 3, pass = bytes[i * 8] & passBit;
      const seen = c === 1 || c === 2;
      const selected = filter === 'all' || (filter === 'fixed' && seen && pass) ||
        (filter === 'missed' && seen && !pass) || (filter === 'broken' && c === 0 && !pass);
      const include = selected && visible[c] && (!holes || (bytes[i * 8 + 1] & 128));
      if (include) ++marked;
      mask.data.set(channels[c], 4 * i);
      mask.data[4 * i + 3] = include ? 255 : 0;
    }
    find('marked').textContent = `${count(marked)} 像素`;
    for (const canvas of grid.querySelectorAll('canvas')) canvas.getContext('2d').putImageData(mask, 0, 0);
  }
  paint();
  find('filter').onchange = () => {
    if (find('filter').value === 'broken' && holes) find('holes').click();
    find('holes').disabled = find('filter').value === 'broken';
    paint();
  };
  find('holes').onclick = () => {
    holes = !holes;
    find('holes').setAttribute('aria-pressed', holes);
    paint();
  };
  for (const button of root.querySelectorAll('[data-class]')) {
    button.onclick = () => {
      const c = Number(button.dataset.class);
      button.setAttribute('aria-pressed', visible[c] = !visible[c]);
      paint();
    };
  }
  find('overlay').onclick = () => {
    find('overlay').setAttribute('aria-pressed', grid.classList.toggle('rec-overlay'));
  };
  find('opacity').oninput = e => grid.style.setProperty('--mask', e.target.value / 100);

  // Start at the nearest candidate to the image center, independent of method outcome.
  let x = side / 2, y = x, closest = Infinity;
  for (let i = 0; i < side * side; i++) {
    if ((bytes[i * 8] & 3) !== 2) continue;
    const u = i % side, v = Math.floor(i / side);
    const distance = (u - side / 2) ** 2 + (v - side / 2) ** 2;
    if (distance < closest) { x = u; y = v; closest = distance; }
  }
  const clamp = n => Math.max(0, Math.min(side - 1, n));
  const pick = (u, v) => {
    x = clamp(u); y = clamp(v);
    evidence(root, scene, bytes, x, y, passBit);
  };
  pick(x, y);
  let start;
  for (const layer of layers) {
    const pane = layer.parentNode;
    pane.onpointerdown = e => { start = e.isPrimary ? e : null; };
    pane.onpointerup = e => {
      if (!start || Math.hypot(e.clientX - start.clientX, e.clientY - start.clientY) > 4) return;
      const rect = layer.getBoundingClientRect();
      pick(Math.floor((e.clientX - rect.left) * side / rect.width),
        Math.floor((e.clientY - rect.top) * side / rect.height));
    };
    pane.onkeydown = e => {
      const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
        Enter: [0, 0], ' ': [0, 0] }[e.key];
      if (!move) return;
      e.preventDefault();
      pick(x + move[0], y + move[1]);
    };
  }
}

export function showRecovery(root, report, id, index, method) {
  const { methods, scenes } = report;
  const scene = scenes.find(s => s.id === id) || scenes.find(s => s.id === '20422596003ac855') || scenes[0];
  const frame = scene.frames.find(f => f.index === Number(index)) || scene.frames[1];
  const slot = scene.frames.indexOf(frame);
  if (!Object.hasOwn(methods, method) || method === 'base') method = 'widecolor';
  const run = frame.runs[method];
  const photo = `${scene.id}/${frame.index}`;
  history.replaceState(null, '', link(scene, frame, method));
  root.innerHTML = `<article class="recovery">
    <div class="row study-head"><h1>ZPressor++ · 可恢复性</h1>
      <div class="segments"><a href="#ablation/${photo}">TriSplat 消融</a>
        <a href="#zpressor/${photo}/mvsplat/dataset">ZPressor 对照</a>
        <a aria-current="true" href="${link(scene, frame, method)}">可恢复性</a></div>
    </div>
    <div class="study-controls">
      ${select('scene', '测试场景', scenes.map(s => [s.id, s.name]), scene.id)}
      <div class="segments">${scene.frames.map(f =>
        `<a href="${link(scene, f, method)}" aria-current="${f === frame}">帧 ${f.index}</a>`).join('')}</div>
      ${select('method', '恢复方法', Object.entries(methods).filter(([k]) => k !== 'base'), method)}
      <a class="rec-live" href="#${scene.id}/dense/duo/t${slot}/rec_${method}/dataset">${icon(Box)}三维对照</a>
    </div>
    <div class="rec-tools"><span>12 张输入 · 数据集位姿 · 6 锚帧 · 301,056 个高斯</span>
      <div>${select('filter', '基线分区筛选', [['all', '全部分区'], ['fixed', '有支持且已恢复'],
        ['missed', '有支持未恢复'], ['broken', '可靠区退化']], 'all')}
        <button id="rec-holes" aria-pressed="false" title="仅标记基线低覆盖像素">仅低覆盖</button></div>
      <div><button id="rec-overlay" aria-pressed="false" title="在三张对照图上叠加基线分区">${icon(Layers)}叠加分区</button>
        <input id="rec-opacity" type="range" min="0" max="100" value="65" aria-label="分区不透明度" title="分区不透明度">
        ${tool('out', ZoomOut, '联动缩小')}<output id="rec-scale"></output>${tool('in', ZoomIn, '联动放大')}
        ${tool('reset', Scan, '还原大小')}</div>
    </div>
    ${frameView(scene, frame, method)}
    <div class="rec-details">
      <div class="rec-point" aria-live="polite">正在读取原图匹配</div>
      <div class="rec-rates"><div>有支持的问题像素恢复<strong>${pct(run.fixed, frame.supported)}</strong>
        <small>${count(run.fixed)} / ${count(frame.supported)} 像素</small></div>
        <div>可靠区退化<strong>${pct(run.broken, frame.counts[0])}</strong>
        <small>${count(run.broken)} / ${count(frame.counts[0])} 像素</small></div></div>
    </div>
    <p>${actions(method)}分区基于恢复前的测试图，仅用于事后诊断。重建与校色均未使用测试照片。</p>
    <details><summary>分区判据与评估范围</summary>
      <p>RGB 平均绝对误差经 3 × 3 平滑后超过 20（0–255），或累积不透明度低于 0.9，记作问题像素。其余为可靠区。恢复后同时满足两项标准，记作达标。</p>
      <p>测试实拍与原始输入通过 RAFT 双向匹配和相机几何检查寻找观测证据。至少两张原图一致支持且覆盖充分时，两种深度估计的较大值超过较小值的 1.25 倍即记为深度冲突。证据不足也可能来自弱纹理、遮挡或匹配失败。分区衡量测试视角上的像素，无法直接推断三维表面积。</p>
    </details>
    ${frameStats(scene, frame, method)}
    ${outcomes(report, scene, frame, method)}
  </article>`;
  root.querySelector('#rec-scene').onchange = e => {
    const next = scenes.find(s => s.id === e.target.value);
    location.hash = link(next, next.frames[slot], method);
  };
  root.querySelector('#rec-method').onchange = e => { location.hash = link(scene, frame, e.target.value); };
  inspect(root.querySelector('.recovery'), scene, frame, report.passBits[method]);
  window.scrollTo(0, 0);
}
