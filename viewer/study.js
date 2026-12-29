import { table, delta } from './results.js';

const groups = {
  scale: ['统一尺度', ['six', 'twelve', 'aligned_six', 'aligned_twelve'],
    '每组对齐前后复用各自的网格。对齐时将预测相机最大间距设为 1，使测试相机与几何处于相同单位。'],
  swap: ['位姿与局部预测', ['aligned_six', 'aligned_pose', 'aligned_fixed', 'aligned_shared'],
    '只输出共有 6 帧的面片。四组依次为原预测、换位姿、换点图及图元属性、同时换两项。各组都对齐尺度。'],
  parts: ['旋转、平移与点图', ['aligned_six', 'rotation', 'translation', 'geometry', 'attributes'],
    '以对齐后的 6 帧为基准，分别替换一个分支。点图控制深度、法线与尺寸。图元属性包含颜色、密度与形状参数。'],
  extra: ['新增三角面', ['aligned_shared', 'aligned_twelve', 'gt_shared', 'gt12'],
    '每对都编码完整 12 张。前者只导出原 6 张的面片，后者加入新面片并重新过滤。左侧为预测相机，右侧为数据集相机。'],
  gt: ['数据集相机', ['aligned_six', 'aligned_twelve', 'gt6', 'gt12'],
    '保持同一份点图与图元属性，只在生成三角形前替换输入相机。数据集轨迹也按照预测深度的单位换算。'],
  raw: ['未对齐的交叉替换', ['six', 'pose', 'fixed', 'shared', 'twelve'],
    '位姿与局部几何保留各自的原始单位。跨组替换时，相机与点图可能出现尺度错配。'],
};
const short = {
  aligned_six: '对齐 · 6 帧', aligned_twelve: '对齐 · 12 帧', aligned_shared: '对齐 · 仅共有 6',
  aligned_pose: '只换位姿', aligned_fixed: '只换局部预测', gt_shared: '标注 · 仅共有 6',
  gt12: '标注 · 12 帧', gt6: '标注 · 6 帧', six: '原始 · 6 帧', twelve: '原始 · 12 帧',
  pose: '只换位姿', fixed: '只换局部预测', shared: '只留共有 6',
};
const avg = (items, getter) => items.reduce((sum, item) => sum + getter(item), 0) / items.length;
const score = (scenes, k, field = 'psnr') => avg(scenes, s => s.runs[k][field]);
const n = (v, places = 2) => v.toFixed(places);
const choice = (values, active) => Object.entries(values).map(([v, name]) =>
  `<option value="${v}" ${v === active ? 'selected' : ''}>${name}</option>`).join('');
const href = (tab, s, frame, group = '', camera = '') =>
  `#${[tab, s.id, frame, group, camera].filter(v => v !== '').join('/')}`;
const source = 'https://github.com/forthloth/trisplat-/blob/main/';
const code = (file, title) => `<a href="${source + file}" rel="noopener" target="_blank">${title}</a>`;
let data;
let errors = false;

function frameView(scene, index, columns, cases) {
  const frame = scene.targets[index];
  return `<div class="study-images" style="--cols:${columns.length + 1}">${[['gt', '真实照片'], ...columns]
    .map(([k, label]) => {
      const m = scene.runs[k]?.frames[index];
      const run = cases.find(c => c.views?.[k]);
      const view = run?.views[k];
      const mode = view?.splats ? 'duo' : view?.model.startsWith('lvsm') ? 'comparison' : 'mesh';
      const url = k === 'gt' ? `#${scene.id}/dense/gt/${index}` :
        view ? `#${scene.id}/${run.variant}/${mode}/t${index}/${view.model}/${view.camera}` : '';
      return `<figure><figcaption>${label}</figcaption>
        <div>${url ? `<a href="${url}" title="打开${k === 'gt' ? '实拍照片' : mode === 'comparison' ? '图像对比' : '三维场景'}">` : ''}
        <img src="study/${scene.id}-${frame}-${k}.webp" width="224" height="224" alt="${label} 第 ${frame} 帧">
        ${m ? '<canvas width="224" height="224" hidden></canvas>' : ''}${url ? '</a>' : ''}</div>
        ${m ? `<strong>${n(m.psnr)} dB</strong><small>SSIM ${n(m.ssim, 3)} · LPIPS ${n(m.lpips, 3)}</small>` :
          `<strong>测试帧 ${frame}</strong><small>RealEstate10K · 224 × 224</small>`}</figure>`;
    }).join('')}</div>`;
}

async function setErrors(root) {
  const view = root.querySelector('.study-images');
  const images = [...view.querySelectorAll('img')];
  root.querySelector('#show-errors').setAttribute('aria-pressed', errors);
  if (errors) {
    try {
      await Promise.all(images.map(img => img.decode()));
    } catch {
      if (view.isConnected) root.querySelector('#study-status').textContent = '图像尚未加载成功';
      return;
    }
    if (!view.isConnected || !errors) return;
    const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
    ctx.canvas.width = ctx.canvas.height = 224;
    const pixels = img => {
      ctx.drawImage(img, 0, 0);
      return ctx.getImageData(0, 0, 224, 224);
    };
    const ref = pixels(images[0]).data;
    for (const img of images.slice(1)) {
      const image = pixels(img), p = image.data;
      for (let i = 0; i < p.length; i += 4) {
        const diff = (Math.abs(ref[i] - p[i]) + Math.abs(ref[i + 1] - p[i + 1]) + Math.abs(ref[i + 2] - p[i + 2])) / 3;
        p[i] = p[i + 1] = p[i + 2] = diff * 4;
      }
      img.nextElementSibling.getContext('2d').putImageData(image, 0, 0);
    }
  }
  for (const img of images.slice(1)) {
    img.hidden = errors;
    img.nextElementSibling.hidden = !errors;
  }
  root.querySelector('#study-status').textContent = errors ? 'RGB 绝对误差均值 × 4' : '单帧指标';
}

function ablation(scene, group) {
  const { scenes, labels } = data;
  const [title, keys, note] = groups[group];
  const { six, twelve } = scene.diag.cameras;
  const row = (label, items) => {
    const raw = avg(items, s => s.raw.delta);
    const value = k => avg(items, s => s.aligned[k]);
    return [label, delta(raw), delta(raw - value('delta')), delta(value('pose')), delta(value('local')),
      delta(value('extra')), delta(value('delta')), delta(score(items, 'gt12') - score(items, 'gt6'))];
  };
  const down = scenes.filter(s => s.raw.delta < 0);
  const stats = scenes.map(s => row(`<a href="${href('ablation', s, s.targets[1], group)}">${s.name}</a>`, [s]));
  stats.push(row('<b>全部均值</b>', scenes));
  if (down.length) stats.push(row(`原下降组均值（${down.length}）`, down));
  const d = scene.aligned;
  return {
    columns: keys.map(k => [k, short[k] || labels[k]]),
    option: choice(Object.fromEntries(Object.entries(groups).map(([k, [name]]) => [k, name])), group),
    note,
    text: `<div class="study-line">
        <b>${scene.name} · 3 帧均值</b>
        <span>原始变化 ${delta(scene.raw.delta)}</span><span>对齐后 ${delta(d.delta)}</span>
        <span>位姿 ${delta(d.pose)}</span><span>局部预测 ${delta(d.local)}</span><span>新增面 ${delta(d.extra)} dB</span>
      </div>
      <p class="diagnosis">预测最大间距 ${n(six.baseline, 4)} → ${n(twelve.baseline, 4)}　共有 6 帧旋转误差 ${n(six.raw.rotation, 3)}° → ${n(twelve.raw.rotation, 3)}°　对齐后平移误差 ${n(six.aligned.translation, 4)} → ${n(twelve.aligned.translation, 4)}　深度相对变化中位数 ${n(scene.diag.depth_change.aligned * 100)}%</p>
      <h2>12 帧相对 6 帧的变化 <small>PSNR · dB</small></h2>
      ${table(['场景', '原始变化', '尺度差额', '位姿', '局部预测', '新增面及清理', '对齐后变化', '标注相机变化'], stats)}
      <p>原始变化 = 尺度差额 + 对齐后变化。对齐后的三项来自同帧交叉替换。位姿与局部预测按两种替换顺序取平均，新增面包括整组网格重新过滤的影响。原下降组按原始分数事后选取。</p>
      <details><summary>分解方法与源码</summary>
      <p>6 张和 12 张共用相同的首尾帧。标注轨迹的最大相机间距为 1。推理时相机头只相对首帧变换，因此预测间距 B 可能偏离 1。保持 PLY 不动，把目标相机平移乘 B，等效于将整份网格除以 B。这里仅使用输入相机预测，不针对目标调参。</p>
      <p>尺度对齐后，以 6 帧原预测为 A。只换成 12 帧预测的相机为 E，只替换点图及图元属性为 D。两者同时替换得到 C，以上只输出共有 6 帧。完整 12 帧输出记为 F。位姿项为 [(E−A)+(C−D)]/2，局部项为 [(D−A)+(C−E)]/2，新增面项为 F−C。</p>
      <p>${code('src/model/encoder/backbone/backbone_local_global.py#L168', '跨视角注意力')} · ${code('src/model/encoder/encoder_trisplat.py#L555', '预测分支与位姿选择')} · ${code('src/model/encoder/common/triangle_adapter.py#L117', '三角顶点')} · ${code('src/mesh/tsdf_gs2d.py#L3150', '导出清理')} · ${code('scripts/repro/run_ablation.py', '消融脚本')}</p></details>
      <h2>${scene.name} · ${title} <small>3 帧均值</small></h2>
      ${table(['实验条件', 'PSNR ↑', 'SSIM ↑', 'LPIPS ↓', '命中率 ↑'], keys.map(k => {
        const r = scene.runs[k];
        return [labels[k], n(r.psnr, 3), n(r.ssim, 4), n(r.lpips, 4), n(r.coverage * 100) + '%'];
      }))}`,
  };
}

function comparison(scene, model, camera, library, frame) {
  const { scenes, models, locked, cap6 } = data;
  const pred = camera === 'pred';
  const suffix = pred ? '_pred' : '';
  const pair = key => [`${key}${suffix}_6`, `${key}${suffix}_12`];
  const tri = pred ? ['aligned_six', 'aligned_twelve'] : ['gt6', 'gt12'];
  const [a, b] = pair(model);
  const tag = models[model].split(' + ')[0];
  const lock = locked && model === 'lvsm' && !pred;
  const cap = cap6 && model === 'mvsplat';
  const capped = `mvsplat_cap6${suffix}_12`;
  const columns = [[tri[0], 'TriSplat · 6'], [tri[1], 'TriSplat · 12'], [a, `${tag} · 6`], [b, `${tag} · 12`]];
  if (lock) columns.push(['lvsm_locked_12', '12 · 固定锚帧']);
  if (cap) columns.push([capped, '12 · 限 6 锚帧']);
  const rows = [['TriSplat', ...tri], ...Object.keys(models).map(m => [
    `<a href="${href('zpressor', scene, frame, m, camera)}">${models[m]}</a>`, ...pair(m)])];
  if (locked && !pred) rows.push(['LVSM · 固定锚帧', 'lvsm_6', 'lvsm_locked_12']);
  if (cap6) rows.push(['MVSplat++ · 限 6 锚帧', pair('mvsplat')[0], capped]);
  const overall = rows.map(([label, six, twelve]) => [label, n(score(scenes, six)), n(score(scenes, twelve)),
    delta(score(scenes, twelve) - score(scenes, six)),
    ...['ssim', 'lpips'].flatMap(k => [six, twelve].map(r => n(score(scenes, r, k), 3))),
    `${scenes.filter(s => s.runs[twelve].psnr > s.runs[six].psnr).length}/${scenes.length}`]);
  const stats = scenes.map(s => {
    const p = k => s.runs[k].psnr;
    const values = [`<a href="${href('zpressor', s, s.targets[1], model, camera)}">${s.name}</a>`,
      n(p(tri[0])), n(p(tri[1])), delta(p(tri[1]) - p(tri[0])), n(p(a)), n(p(b)), delta(p(b) - p(a))];
    if (lock) values.push(n(p('lvsm_locked_12')));
    if (cap) values.push(n(p(capped)));
    return values;
  });
  const anchorLinks = (k, variant) => {
    const inputs = library.find(s => s.id === scene.id).cases.find(c => c.variant === variant).inputs;
    return scene.runs[k].anchors.map(id =>
      `<a href="#${scene.id}/${variant}/photo/${inputs.findIndex(i => i.index === id)}">${id}</a>`).join(' · ');
  };
  const pooled = scene.runs[b].pooled;
  return {
    columns,
    option: choice(models, model),
    note: `${pred ? '共用 TriSplat 预测的输入相机，按最大间距统一尺度。' : '共用数据集输入位姿，TriSplat 在生成三角形前替换位姿。'}${lock ? '固定锚帧组仍编码 12 张，沿用 6 张时的锚帧，重新选择支持视角。' : ''}${cap ? '额外一组将输出限制在 6 个锚帧，仍从 12 帧中自适应选择。' : ''}${pooled ? `本次 pixelSplat 压缩器上限为 ${pooled} 个空间 token 和 ${scene.runs[b].budget} 个锚帧。` : ''}`,
    text: `<div class="study-line"><b>${tag} · 锚帧</b><span>6 帧组　${anchorLinks(a, 'wide')}</span><span>12 帧组　${anchorLinks(b, 'dense')}</span>${cap ? `<span>限 6 组　${anchorLinks(capped, 'dense')}</span>` : ''}</div>
      <h2>同相机条件下的模型对比 <small>7 个场景等权均值</small></h2>
      ${table(['模型', 'PSNR 6', 'PSNR 12', '变化 dB', 'SSIM 6', 'SSIM 12', 'LPIPS 6', 'LPIPS 12', 'PSNR 改善'], overall)}
      <p>每个条件使用同样的 224 × 224 输入与 21 个测试视角。TriSplat 渲染完整网格，MVSplat 与 pixelSplat 用 CPU 复现高斯光栅化，LVSM 直接生成图像。PSNR 和 SSIM 越高越好，LPIPS 越低越好。分数反映新视角图像质量，无法衡量表面精度。</p>
      <h2>${models[model]} <small>分场景 PSNR · dB</small></h2>
      ${table(['场景', 'TriSplat 6', 'TriSplat 12', '变化', `${tag} 6`, `${tag} 12`, '变化', ...(lock ? ['固定锚帧 12'] : cap ? ['限 6 锚帧 12'] : [])], stats)}
      <p>锚帧按原视频编号。ZPressor++ 的压缩器可以从特征选帧，完整的重建或视图生成仍使用相机信息。公开权重训练尺寸为 256 × 256，这里固定为 224 × 224。CPU 光栅器经过数值测试，尚未与 CUDA 逐像素对齐。</p>
      <p><a href="https://github.com/ziplab/ZPressor" target="_blank" rel="noopener">ZPressor 项目</a> · ${code('scripts/repro/score_zpressor.py', '统一评测代码')}</p>`,
  };
}

export async function showStudy(root, library, tab, id, frame, group, camera) {
  const route = location.hash;
  if (!data) {
    root.innerHTML = '<p class="empty">正在读取实验结果</p>';
    try {
      const response = await fetch('study.json');
      if (!response.ok) throw new Error(response.statusText);
      data = await response.json();
    } catch {
      root.innerHTML = '<p class="empty">结果读取失败，请刷新页面</p>';
      return;
    }
    if (route !== location.hash) return;
  }
  const { scenes, models } = data;
  const hasModels = Object.keys(models).length > 0;
  if (!hasModels) tab = 'ablation';
  const compare = tab === 'zpressor';
  const scene = scenes.find(s => s.id === id) || scenes.find(s => s.id === '79ce50fb7b021e1d') || scenes[0];
  frame = scene.targets.includes(Number(frame)) ? Number(frame) : scene.targets[1];
  group = Object.hasOwn(compare ? models : groups, group) ? group : compare ? Object.keys(models)[0] : 'scale';
  camera = compare ? (camera === 'dataset' ? 'dataset' : 'pred') : '';
  const link = (s = scene, f = frame, g = group, c = camera) => href(tab, s, f, g, c);
  history.replaceState(null, '', link());
  const info = compare ? comparison(scene, group, camera, library, frame) : ablation(scene, group);
  const recovery = library.find(s => s.id === scene.id).cases.some(c => c.views?.rec_widecolor_12);
  root.innerHTML = `<article>
    <div class="row study-head"><h1>长跨度重建 · 6 → 12 帧</h1>
      ${hasModels ? `<div class="segments"><a aria-current="${!compare}" href="${href('ablation', scene, frame)}">TriSplat 消融</a>
        <a aria-current="${compare}" href="${href('zpressor', scene, frame)}">ZPressor 对照</a>
        ${recovery ? `<a href="${href('recovery', scene, frame)}">可恢复性</a>` : ''}</div>` : ''}
    </div>
    <div class="study-controls">
      <select id="study-scene" aria-label="测试场景">${choice(Object.fromEntries(scenes.map(s => [s.id, s.name])), scene.id)}</select>
      <div class="segments">${scene.targets.map(f => `<a href="${link(scene, f)}" aria-current="${f === frame}">帧 ${f}</a>`).join('')}</div>
      <select id="study-group" aria-label="实验组">${info.option}</select>
      ${compare ? `<select id="study-camera" aria-label="输入相机">${choice({pred: '预测相机', dataset: '数据集相机'}, camera)}</select>` : ''}
      <button id="show-errors" class="icon" title="显示绝对误差" aria-label="显示绝对误差"><i data-lucide="scan-line"></i></button>
    </div>
    ${frameView(scene, scene.targets.indexOf(frame), info.columns, library.find(s => s.id === scene.id).cases)}
    <div class="study-note"><span id="study-status">单帧指标</span>${info.note}</div>
    ${info.text}
  </article>`;
  root.querySelector('#show-errors').replaceChildren(document.querySelector('[data-mode=error] svg').cloneNode(true));
  root.querySelector('#study-scene').onchange = e => {
    const next = scenes.find(s => s.id === e.target.value);
    location.hash = link(next, next.targets[scene.targets.indexOf(frame)]);
  };
  root.querySelector('#study-group').onchange = e => { location.hash = link(scene, frame, e.target.value); };
  if (compare) root.querySelector('#study-camera').onchange = e => { location.hash = link(scene, frame, group, e.target.value); };
  root.querySelector('#show-errors').onclick = () => { errors = !errors; setErrors(root); };
  setErrors(root);
  window.scrollTo(0, 0);
}
