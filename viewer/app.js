import {
  createIcons, Box, ChartNoAxesColumn, Github, X, Search, PanelLeft, Info, Images,
  Columns2, ScanLine, GripVertical, Focus, Scan, Orbit, Triangle, Video, Maximize, FlaskConical,
  Camera, ZoomIn, ZoomOut, ChevronDown, Layers,
} from 'lucide';
import { createViewer } from './mesh.js';
import { createZoom } from './photo.js';
import { results } from './results.js';
import { showStudy } from './study.js';
import { showRecovery } from './recovery.js';

createIcons({ icons: { Box, ChartNoAxesColumn, Github, X, Search, PanelLeft, Info,
  Images, Columns2, ScanLine, GripVertical, Focus, Scan, Orbit, Triangle, Video, Maximize, FlaskConical,
  Camera, ZoomIn, ZoomOut, ChevronDown, Layers } });
const $ = id => document.getElementById(id);
const pressed = (element, value) => element.setAttribute('aria-pressed', value);
const choose = (group, key, value) => {
  for (const el of $(group).querySelectorAll('button')) pressed(el, el.dataset[key] === String(value));
};
const labels = { base: '基准 6 帧', short: '短跨度 6 帧', wide: '长跨度 6 帧', dense: '长跨度 12 帧', extrapolate: '范围外' };
const models = {
  tri: 'TriSplat', mvsplat: 'MVSplat + ZPressor++', mvsplat_v1: 'MVSplat + ZPressor',
  pixelsplat: 'pixelSplat + ZPressor++', mvsplat_cap6: 'MVSplat++ · 限 6 锚帧',
  lvsm: 'LVSM + ZPressor++', lvsm_locked: 'LVSM++ · 固定锚帧',
};
const cameras = { raw: '原始', pred: '预测位姿', dataset: 'GT 位姿' };
const fmt = value => value.toLocaleString('zh-CN');
const pc = n => `${(n * 100).toFixed(2)}%`;
const modes = ['mesh', 'photo', 'gt', 'comparison', 'error'];
const src = file => `data/${file}`;
const defaultId = '36fc018c7b62b997';
let scenes, scene, run, mode, viewer, current, loaded, loading, views, pairing, recovery;
let input = 0, target = 0, filter = 'all', onTarget = false, photoScale = 1, imageRequest = 0;
let needsFocus = true;

function library() {
  const search = $('query').value.toLowerCase().trim();
  const items = scenes.filter(s => (filter === 'all' || s.cases.some(c => c.variant === filter))
    && (s.id.includes(search) || s.name.includes(search)));
  $('count').textContent = items.length;
  $('list').innerHTML = items.map(s => {
    const thumb = s.cases[0].inputs[2];
    const subtitle = ['基准', '基准 · 外推', '跨度对照'][s.cases.length - 1];
    return `<button class="scene" data-id="${s.id}" aria-pressed="${s === scene}">
      <img src="${src(thumb.image)}" alt="" loading="lazy">
      <span>${s.name}<small>${subtitle} <code>${s.id.slice(0, 6)}</code></small></span></button>`;
  }).join('') || '<p class="empty">没有匹配的场景</p>';
}
function closeLibrary() { document.body.classList.remove('drawer'); }
$('open').onclick = () => document.body.classList.add('drawer');
$('close').onclick = $('shade').onclick = closeLibrary;
$('query').oninput = library;
$('filters').onclick = event => {
  const selection = event.target.closest('button');
  if (!selection) return;
  filter = selection.dataset.filter;
  choose('filters', 'filter', filter);
  library();
};
$('list').onclick = event => {
  const id = event.target.closest('button')?.dataset.id;
  if (!id) return;
  const next = scenes.find(s => s.id === id);
  const keep = next.cases.length === 3 && run?.baseline && ['wide', 'all'].includes(filter);
  select(next, keep ? run.variant : filter, keep ? activeMode() : filter === 'extrapolate' ? 'comparison' : 'mesh',
    keep ? activeIndex() : '', keep ? current.model : 'tri', keep ? current.camera : 'raw');
};

function showNotice(message = '') {
  $('notice').hidden = !message;
  $('notice').textContent = message;
}
const activeMode = () => pairing && mode === 'mesh' ? 'duo' : mode;
const activeIndex = () => onTarget ? `t${target}` : `${input}`;
const paired = () => pairing && mode === 'mesh';
const baseline = () => current.recovery ? 'mvsplat_cap6' : 'tri';
const inputs = () => run.inputs.map(item => {
  if (current.camera === 'dataset') return { ...item, pose: item.gtPose };
  if (current.camera === 'raw') return item;
  const pose = item.pose.map((row, i) => row.map((v, j) => i < 3 && j === 3 ? v / run.baseline : v));
  return { ...item, pose };
});
const targets = () => run.frames.map(f => ({ ...f, pose: f.gtPose }));
function focus() {
  if (!viewer || !loaded) return;
  if ($('spin').getAttribute('aria-pressed') === 'true') $('spin').click();
  viewer.focus(onTarget ? targets()[target] : inputs()[input]);
  needsFocus = false;
}
function geometry() {
  const left = views.find(v => v.model === baseline() && v.camera === current.camera);
  return {
    primary: current.splats || current.mesh || run.mesh,
    left: paired() ? left.splats || left.mesh || run.mesh : null,
    scale: current.camera === 'raw' ? 1 : run.baseline,
    inputs: inputs(), targets: targets(),
  };
}
async function loadScene() {
  const data = geometry();
  const signature = [data.primary.file, data.left?.file, current.camera, run.variant].join('/');
  if (loaded === signature) {
    if (needsFocus) focus();
    return;
  }
  showNotice(current.splats ? '正在加载三维高斯' : '正在加载三维网格');
  if (loading === signature) return;
  loading = signature;
  loaded = null;
  $('viewport').style.visibility = 'hidden';
  try {
    viewer ??= createViewer($('viewport'));
    viewer.setSplit(Number($('live-split').value) / 100);
    if (await viewer.load(data)) {
      loaded = signature;
      $('viewport').style.visibility = '';
      if (mode === 'mesh') {
        if (needsFocus) focus();
        showNotice();
      }
    }
  } catch (error) {
    if (error.name !== 'AbortError' && signature === loading) {
      console.error(error);
      if (mode === 'mesh') showNotice(viewer ? '三维数据载入失败，请重试' : '浏览器无法启动 WebGL，照片和对比图仍可查看');
    }
  } finally {
    if (signature === loading) loading = null;
  }
}

function metrics() {
  const one = ['comparison', 'error', 'gt'].includes(mode);
  const frame = one ? current.frames[target] : current;
  const quality = [
    ['PSNR', `${frame.psnr.toFixed(2)} <small>dB</small>`, '峰值信噪比，越高越好'],
    ['SSIM', frame.ssim.toFixed(3), '结构相似度，越高越好'],
    ['LPIPS', frame.lpips.toFixed(3), 'VGG 感知距离，越低越好'],
  ];
  const details = current.anchors ? [
    ['锚帧', `${current.anchors.length} / ${run.inputs.length}`, current.anchors.join(', ')],
    current.splats ? ['高斯总数', fmt(current.splats.total), '离线评测使用的高斯个数'] :
      ['输出', 'RGB', 'LVSM 直接生成二维图像'],
    ['推理耗时', `${current.time.toFixed(2)} <small>s</small>`, '本机推理计时'],
  ] : [
    ['命中率', pc(frame.coverage), '至少命中一个三角面的射线比例'],
    ['三角面', fmt(current.mesh?.total || run.faces), '完整后处理网格的三角形数量'],
    ['编码耗时', `${run.time.toFixed(2)} <small>s</small>`, '原始 CPU 前向，不含导出与渲染'],
  ];
  const fields = paired() ? [baseline(), current.model].flatMap((key, index) => {
    const v = views.find(i => i.model === key && i.camera === current.camera);
    const label = current.recovery ? ['恢复前', '恢复后'][index] : models[key].split(/[ +]/)[0];
    return [['PSNR', `${v.psnr.toFixed(2)} <small>dB</small>`], ['SSIM', v.ssim.toFixed(3)],
      ['LPIPS', v.lpips.toFixed(3)]].map(([name, value]) => [`${label} ${name}`, value, `${models[key]} · 测试帧均值`]);
  }) : [...quality, ...details];
  $('stats').innerHTML = fields.map(([name, value, title]) =>
    `<div title="${title}"><span>${name}</span><b>${value}</b></div>`).join('');
}
function page(name) {
  closeLibrary();
  for (const id of ['browse', 'analysis', 'experiments']) pressed($(id), name === id);
  document.querySelector('main').hidden = name !== 'browse';
  $('results').hidden = name !== 'analysis';
  $('study').hidden = name !== 'experiments';
  if (name !== 'browse') viewer?.show(false);
}

function caption() {
  if (!current) return;
  const id = onTarget ? `测试帧 ${run.frames[target].index}` : `输入帧 ${run.inputs[input].index}`;
  const model = models[current.model].split(/[ +]/)[0];
  const item = current.splats || current.mesh || run.mesh;
  const text = {
    mesh: `${current.splats ? `高斯预览 ${fmt(item.count)}` : item.step ? `抽样 ${fmt(item.count)} 面` : '完整网格'} · 3 帧均值`,
    photo: `${id} · 3 帧均值`, gt: `${id} · ${model} 指标`,
    comparison: `${id} · 单帧指标`, error: `${id} · RGB 绝对误差 × 4`,
  };
  $('caption').textContent = text[mode] + (mode !== 'mesh' && photoScale > 1 ? ` · ${photoScale.toFixed(1)}×` : '');
}
const zoom = createZoom($('stage'), value => {
  photoScale = value;
  $('zoom-in').disabled = value >= 8;
  $('zoom-out').disabled = value <= 1;
  caption();
});
$('zoom-in').onclick = () => zoom.zoom(1.5);
$('zoom-out').onclick = () => zoom.zoom(1 / 1.5);
$('zoom-reset').onclick = zoom.reset;
function studyPhoto(key) {
  return `study/${scene.id}-${run.frames[target].index}-${key}.webp`;
}
async function showImage(serial) {
  const f = run.frames[target];
  const gt = run.baseline ? studyPhoto('gt') : src(f.gt);
  const render = current.key ? studyPhoto(current.key) : src(f.render);
  const surface = document.querySelector(`#${mode === 'gt' ? 'photo' : mode} .pair`);
  const img = surface.querySelector('img');
  zoom.set(surface, surface.querySelectorAll('img'));
  try {
    if (mode === 'photo' || mode === 'gt') {
      img.src = mode === 'photo' ? src(run.inputs[input].image) : gt;
      img.alt = mode === 'photo' ? '输入照片' : 'GT 实拍测试帧';
    } else if (mode === 'comparison') {
      $('gt').src = gt;
      $('pred').src = render;
      $('pred').alt = models[current.model];
      $('pred-label').textContent = models[current.model];
    } else if (!current.key) {
      img.src = src(f.error);
    } else {
      img.removeAttribute('src');
      const [a, b] = await Promise.all([gt, render].map(async file => {
        const layer = new Image();
        layer.src = file;
        await layer.decode();
        return layer;
      }));
      if (serial !== imageRequest) return;
      const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
      ctx.canvas.width = ctx.canvas.height = 224;
      const read = layer => {
        ctx.drawImage(layer, 0, 0);
        return ctx.getImageData(0, 0, 224, 224);
      };
      const ref = read(a).data, out = read(b), data = out.data;
      for (let i = 0; i < data.length; i += 4) {
        const d = [0, 1, 2].reduce((sum, c) => sum + Math.abs(ref[i+c] - data[i+c]), 0);
        data[i] = data[i+1] = data[i+2] = d * 4 / 3;
      }
      ctx.putImageData(out, 0, 0);
      img.src = ctx.canvas.toDataURL();
    }
    await Promise.all([...surface.querySelectorAll('img')].map(layer => layer.decode()));
  } catch {
    if (serial === imageRequest) showNotice('图片载入失败，请重试');
  }
}

function controls() {
  const options = [...new Set(views.map(v => v.model))];
  const available = views.filter(v => v.model === current.model);
  const quick = !run.baseline && scene.cases.some(c => c.views && Object.values(c.views).some(v => v.splats));
  $('reconstruction').hidden = !quick && options.length < 2;
  $('quick-pair').hidden = !quick;
  $('model').parentElement.hidden = quick;
  $('model').innerHTML = options.map(key =>
    `<option value="${key}">${models[key]}${key.startsWith('lvsm') ? ' · 2D' : ''}</option>`).join('');
  $('model').value = current.model;
  $('poses').hidden = quick;
  $('poses').innerHTML = available.map(v => `<button data-pose="${v.camera}"
    title="${v.camera === 'pred' ? '按预测轨迹最大间距对齐尺度' : v.camera === 'dataset' ? '使用数据集标注的输入相机重建' : 'TriSplat 原始尺度'}"
    aria-pressed="${current === v}">${cameras[v.camera]}</button>`).join('');
  $('pair-3d').hidden = quick || !views.some(v => v.splats) || current.model.startsWith('lvsm');
  $('pair-3d').title = current.recovery ? '与恢复前的 ZPressor++ 联动对照' : '与同位姿的 TriSplat 联动对比';
  $('recover').hidden = !run.views?.rec_widecolor_12;
  pressed($('pair-3d'), paired());
  const meshButton = document.querySelector('[data-mode=mesh]');
  meshButton.disabled = current.model.startsWith('lvsm');
  meshButton.title = meshButton.disabled ? 'LVSM 只输出二维图像' : '自由视角';
  $('wire').hidden = !!current.splats && (!paired() || !!current.recovery);
  $('live-pair').hidden = !paired();
  const left = current.recovery ? '恢复前' : 'TriSplat';
  $('live-pair').querySelector('.left').textContent = left;
  $('live-split').setAttribute('aria-label', `${left}三维画面占比`);
  $('live-label').textContent = current.recovery ? '恢复后' : models[current.model];
}
function update() {
  page('browse');
  controls();
  choose('modes', 'mode', mode);
  choose('inputs', 'i', onTarget ? -1 : input);
  choose('targets', 'i', onTarget ? target : -1);
  $('photo').hidden = !['photo', 'gt'].includes(mode);
  $('comparison').hidden = mode !== 'comparison';
  $('error').hidden = mode !== 'error';
  $('viewport').hidden = $('tools').hidden = mode !== 'mesh';
  $('zoom-tools').hidden = mode === 'mesh';
  viewer?.show(mode === 'mesh');
  showNotice();
  ++imageRequest;
  if (mode === 'mesh') {
    zoom.set(null);
    loadScene();
  } else showImage(imageRequest);
  caption();
  metrics();
  const config = current.key ? `/${current.model}/${current.camera}` : '';
  const index = mode === 'mesh' ? activeIndex() : onTarget ? target : input;
  history.replaceState(null, '', `#${scene.id}/${run.variant}/${activeMode()}/${index}${config}`);
}

function thumbs(list, field) {
  return list.map((item, i) => {
    const text = field === 'gt' && run.variant === 'extrapolate' ? ['近', '中', '远'][i] : '';
    return `<button data-i="${i}" title="${field === 'gt' ? '测试' : '输入'}帧 ${item.index}">
      <img src="${src(item[field])}" alt=""><span>${text} ${item.index}</span></button>`;
  }).join('');
}
function configure(model, camera, duo) {
  if (duo && (model === 'tri' || !model)) model = 'mvsplat';
  const compatible = views.filter(v => v.model === model);
  current = compatible.find(v => v.camera === camera) || compatible.find(v => v.camera === 'pred')
    || compatible[0] || views[0];
  pairing = !!(duo && current.splats);
  if (mode === 'mesh' && current.model.startsWith('lvsm')) {
    mode = 'comparison';
    onTarget = true;
  }
}
function select(next, variant, view, index = '', model = 'tri', camera = 'raw') {
  const previous = scene;
  scene = next;
  run = scene.cases.find(c => c.variant === variant) || scene.cases[0];
  views = [{ ...run, model: 'tri', camera: 'raw' },
    ...Object.entries(run.views || {}).map(([key, v]) => ({ key, ...v }))];
  mode = modes.includes(view) ? view : 'mesh';
  index = String(index);
  onTarget = ['comparison', 'error', 'gt'].includes(mode) || (mode === 'mesh' && index.startsWith('t'));
  const slot = Number(index.replace(/^t/, ''));
  input = !onTarget && index && run.inputs[slot] ? slot : Math.floor((run.inputs.length - 1) / 2);
  target = onTarget && run.frames[slot] ? slot : 0;
  configure(model, camera, view === 'duo');
  $('title').textContent = scene.name;
  $('identity').textContent = scene.id;
  choose('list', 'id', scene.id);
  $('variants').innerHTML = scene.cases.map(c => `<button data-variant="${c.variant}"
    aria-pressed="${run === c}">${labels[c.variant]}</button>`).join('');
  $('inputs').innerHTML = thumbs(run.inputs, 'image');
  $('targets').innerHTML = thumbs(run.frames, 'gt');
  $('n-input').textContent = run.inputs.length;
  $('n-target').textContent = run.frames.length;
  $('test-type').textContent = run.variant === 'extrapolate' ? '范围外' : '范围内';
  $('span').textContent = `跨度 ${run.span} 帧 · 转角 ${run.turn.toFixed(1)}°`;
  if (previous !== scene) {
    $('split').value = $('live-split').value = 50;
    $('split').oninput();
    $('live-split').oninput();
    zoom.reset();
  }
  needsFocus = true;
  update();
  const tile = $('inputs').children[input];
  $('inputs').scrollLeft = onTarget ? 0 : tile.offsetLeft - $('inputs').clientWidth / 2 + tile.clientWidth / 2;
}

$('variants').onclick = e => {
  const variant = e.target.closest('button')?.dataset.variant;
  if (!variant || variant === run.variant) return;
  const next = scene.cases.find(c => c.variant === variant);
  const matching = next.inputs.findIndex(f => f.index === run.inputs[input].index);
  const idx = onTarget ? activeIndex() : matching >= 0 ? matching : '';
  const model = current.recovery || current.model === 'mvsplat_cap6' ? 'mvsplat' : current.model === 'lvsm_locked' ? 'lvsm' : current.model;
  select(scene, variant, scene.cases.length === 2 ? 'comparison' : activeMode(), idx, model, current.camera);
};
$('quick-pair').onclick = () => select(scene, 'dense', 'duo', `t${target}`, 'mvsplat', 'dataset');
$('pair-3d').onclick = () => {
  const enabled = !paired();
  mode = 'mesh';
  configure(current.model, current.camera === 'raw' ? 'dataset' : current.camera, enabled);
  if (enabled && Math.abs(Number($('live-split').value) - 50) > 45) {
    $('live-split').value = 50;
    $('live-split').oninput();
  }
  update();
};
$('model').onchange = e => {
  const model = e.target.value;
  configure(model, current.camera === 'raw' ? 'dataset' : current.camera, pairing && model !== 'tri');
  update();
};
$('poses').onclick = e => {
  const pose = e.target.closest('button')?.dataset.pose;
  if (!pose || pose === current.camera) return;
  configure(current.model, pose, pairing);
  update();
};
$('modes').onclick = e => {
  const view = e.target.closest('button')?.dataset.mode;
  if (!view || view === mode) return;
  mode = view;
  if (mode !== 'mesh') {
    onTarget = mode !== 'photo';
    needsFocus = true;
  }
  update();
};
$('inputs').onclick = e => {
  const button = e.target.closest('button');
  if (!button) return;
  input = Number(button.dataset.i);
  onTarget = false;
  if (mode !== 'mesh') mode = 'photo';
  needsFocus = true;
  update();
};
$('targets').onclick = e => {
  const button = e.target.closest('button');
  if (!button) return;
  target = Number(button.dataset.i);
  onTarget = true;
  if (mode === 'photo' || (mode === 'mesh' && !run.baseline)) mode = 'comparison';
  needsFocus = true;
  update();
};

function divider(id, area) {
  const slider = $(id), handle = slider.previousElementSibling;
  slider.oninput = () => {
    area.style.setProperty('--pos', `${slider.value}%`);
    if (id === 'live-split') viewer?.setSplit(Number(slider.value) / 100);
  };
  handle.onpointerdown = e => {
    handle.setPointerCapture(e.pointerId);
    slider.focus({ preventScroll: true });
  };
  handle.onpointermove = e => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    const box = area.getBoundingClientRect();
    slider.value = (e.clientX - box.left) * 100 / box.width;
    slider.oninput();
  };
  handle.ondblclick = () => { slider.value = 50; slider.oninput(); };
}
divider('split', document.querySelector('#comparison .pair'));
divider('live-split', $('live-pair'));
$('home').onclick = focus;
$('fit').onclick = () => viewer?.fit();
for (const [id, action] of [['spin', 'spin'], ['wire', 'toggleWire'], ['frustum', 'toggleCameras']]) {
  $(id).onclick = () => {
    const value = $(id).getAttribute('aria-pressed') !== 'true';
    pressed($(id), value);
    viewer?.[action](value);
  };
}
$('expand').onclick = () => {
  const full = $('stage').classList.toggle('expanded');
  pressed($('expand'), full);
};
window.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeLibrary();
    $('stage').classList.remove('expanded');
    pressed($('expand'), false);
  }
});
$('info').onclick = () => {
  const rows = [
    ['重建方法', models[current.model]],
    ['输入相机', current.camera === 'dataset' ? '数据集 GT 位姿' : current.camera === 'pred' ? '预测位姿 · 统一尺度' : '预测位姿 · 原始尺度'],
    ['输入帧', run.inputs.map(i => i.index).join(', ')],
    ['测试帧', run.frames.map(i => i.index).join(', ')],
    ['最近输入距离（归一化）', run.frames.map(i => i.distance.toFixed(3)).join(', ')],
  ];
  if (current.anchors) rows.push(['锚帧', current.anchors.join(', ')], ['本机推理', `${current.time.toFixed(3)} s`]);
  if (current.splats) rows.push(['网页高斯 / 原始高斯', `${fmt(current.splats.count)} / ${fmt(current.splats.total)}`]);
  if (current.camera === 'raw') rows.push(
    ['平均旋转误差', `${run.rotation.toFixed(3)}°`],
    ['平均平移误差（归一化）', run.translation.toFixed(4)],
    ['候选面 / 后处理面', `${fmt(run.candidates)} / ${fmt(run.faces)}`],
    ['边界边占比 / 共享边', `${pc(run.boundary)} / ${fmt(run.shared)}`],
    ['编码 / 网格构建计时', `${run.time.toFixed(3)} s / ${run.export.toFixed(3)} s`]);
  $('detail').innerHTML = `<p>${scene.name} · ${labels[run.variant]}</p>
    <dl>${rows.map(([name, value]) => `<dt>${name}</dt><dd>${value}</dd>`).join('')}</dl>
    <p>GT 实拍是保留的测试照片。GT 位姿沿用数据集标注的输入相机，三维几何由所选模型预测。数据集没有提供真实三维网格。</p>
    ${current.splats ? '<p>实时高斯预览按首帧方向固定颜色并量化形状。网页抽样版本对不透明度与大小做补偿。图像对比与指标使用原始高斯和球谐颜色的离线渲染。</p>' : ''}
    ${current.model === 'tri' || (paired() && !current.recovery) ? `<p>TriSplat 测试图使用完整网格、Open3D 最近命中和 2 倍超采样。${run.mesh.step ? '网页优先保留输入相机可见的面片，抽样可能引入额外空隙。' : ''}</p>` : ''}
    ${current.model.startsWith('lvsm') ? '<p>LVSM 直接生成测试机位的 RGB 图像，仅提供二维结果。</p>' : ''}`;
  document.querySelector('dialog').showModal();
};
$('dismiss').onclick = () => document.querySelector('dialog').close();
$('browse').onclick = () => {
  const [tab, id, frame, model, camera] = location.hash.slice(1).split('/');
  if (['ablation', 'zpressor', 'recovery'].includes(tab) && id) {
    const frames = scenes.find(s => s.id === id).cases.find(c => c.variant === 'dense').frames;
    const idx = Math.max(0, frames.findIndex(f => f.index === Number(frame)));
    if (tab === 'recovery') location.hash = `${id}/dense/duo/t${idx}/rec_${model}/dataset`;
    else location.hash = tab === 'zpressor' ? `${id}/dense/duo/t${idx}/${model}/${camera}` : `${id}/dense/mesh/t${idx}/tri/pred`;
  } else if (run) update();
  else if (scenes) select(scenes[0]);
};
$('analysis').onclick = () => {
  if (!scenes) return;
  page('analysis');
  history.replaceState(null, '', '#results');
};
$('recover').onclick = () => {
  location.hash = `recovery/${scene.id}/${run.frames[target].index}/${current.recovery ? current.model.slice(4) : 'widecolor'}`;
};
$('experiments').onclick = () => {
  if (!scenes || !$('study').hidden) return;
  const here = scene?.cases.length === 3 && !document.querySelector('main').hidden;
  if (here && current.recovery) return $('recover').click();
  const model = current?.model.replace('_cap6', '').replace('_locked', '');
  location.hash = !here ? 'ablation' : model === 'tri' ? `ablation/${scene.id}/${run.frames[target].index}` :
    `zpressor/${scene.id}/${run.frames[target].index}/${model}/${current.camera}`;
};

async function navigate() {
  if (!scenes) return;
  const [id, variant, view, index, config, pose] = location.hash.slice(1).split('/');
  if (id === 'results') return $('analysis').click();
  if (id === 'recovery' && models.rec_widecolor) {
    page('experiments');
    const route = location.hash;
    if (!recovery) {
      $('study').innerHTML = '<p class="empty">正在读取恢复实验</p>';
      try {
        const response = await fetch('recovery.json');
        if (!response.ok) throw new Error(response.statusText);
        recovery = await response.json();
      } catch {
        if (route === location.hash) $('study').innerHTML = '<p class="empty">结果读取失败，请刷新页面</p>';
        return;
      }
    }
    if (route === location.hash) showRecovery($('study'), recovery, variant, view, index);
    return;
  }
  if (!$('experiments').hidden && ['ablation', 'zpressor'].includes(id)) {
    page('experiments');
    showStudy($('study'), scenes, id, variant, view, index, config);
    return;
  }
  const next = scenes.find(s => s.id === id) || scenes[0];
  if (!$('list').querySelector(`[data-id="${next.id}"]`)) {
    filter = 'all';
    $('query').value = '';
    choose('filters', 'filter', filter);
    library();
  }
  select(next, variant, view, index, config, pose);
  $('list').querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest' });
}

try {
  const response = await fetch('scenes.json');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  scenes = await response.json();
  for (const c of scenes.flatMap(s => s.cases)) {
    for (const v of Object.values(c.views || {})) {
      if (v.recovery) models[v.model] = `恢复 · ${v.recovery}`;
    }
  }
  scenes.sort((a, b) => Number(b.id === defaultId) - Number(a.id === defaultId));
  library();
  $('results').innerHTML = results(scenes, !$('experiments').hidden);
  navigate();
  window.addEventListener('hashchange', navigate);
} catch (error) {
  console.error(error);
  showNotice('场景加载失败，请检查本地数据或网络连接');
}
