import {
  createIcons, Box, ChartNoAxesColumn, Github, X, Search, PanelLeft, Info, Images,
  Columns2, ScanLine, GripVertical, Focus, Scan, Orbit, Triangle, Video, Maximize, FlaskConical,
} from 'lucide';
import { createViewer } from './mesh.js';
import { results } from './results.js';
import { showStudy } from './study.js';

createIcons({ icons: { Box, ChartNoAxesColumn, Github, X, Search, PanelLeft, Info,
  Images, Columns2, ScanLine, GripVertical, Focus, Scan, Orbit, Triangle, Video, Maximize, FlaskConical } });
const $ = id => document.getElementById(id);
const pressed = (element, value) => element.setAttribute('aria-pressed', value);
const choose = (group, key, value) => {
  for (const el of $(group).querySelectorAll('button')) pressed(el, el.dataset[key] === String(value));
};
const labels = { base: '基准 6 帧', short: '短跨度 6 帧', wide: '长跨度 6 帧', dense: '长跨度 12 帧', extrapolate: '范围外' };
const fmt = value => value.toLocaleString('zh-CN');
const pc = n => `${(n * 100).toFixed(2)}%`;
const modes = ['mesh', 'photo', 'comparison', 'error'];
const src = file => `data/${file}`;
const defaultId = '36fc018c7b62b997';
let scenes, scene, run, mode, viewer, loaded, loading;
let input = 0, target = 0, filter = 'all';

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
  select(next, filter === 'all' ? next.cases[0].variant : filter, filter === 'extrapolate' ? 'comparison' : 'mesh');
};

function showNotice(message = '') {
  $('notice').hidden = !message;
  $('notice').textContent = message;
}
async function loadMesh() {
  if (loaded === run.mesh.file) {
    showNotice();
    return;
  }
  showNotice('正在加载三维网格');
  if (loading === run.mesh.file) return;
  const file = loading = run.mesh.file;
  loaded = null;
  try {
    viewer ??= createViewer($('viewport'));
    if (await viewer.load(run)) {
      loaded = file;
      viewer.focus(run.inputs[input]);
      showNotice();
    }
  } catch (error) {
    if (error.name !== 'AbortError' && file === loading) {
      console.error(error);
      if (mode === 'mesh') showNotice(viewer ? '网格载入失败，请重试' : '浏览器无法启动 WebGL，照片和对比图仍可查看');
    }
  } finally {
    if (file === loading) loading = null;
  }
}

function metrics(frame) {
  const fields = [
    ['PSNR', `${frame.psnr.toFixed(2)} <small>dB</small>`, '峰值信噪比，越高越好'],
    ['SSIM', frame.ssim.toFixed(3), '结构相似度，越高越好'],
    ['LPIPS', frame.lpips.toFixed(3), 'VGG 感知距离，越低越好'],
    ['命中率', pc(frame.coverage), '至少命中一片三角形的射线比例'],
    ['三角面', fmt(run.faces), '完整后处理网格的三角形数量'],
    ['编码耗时', `${run.time.toFixed(2)} <small>s</small>`, 'CPU 单次前向，不含导出与渲染'],
  ];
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
function update() {
  const f = run.frames[target];
  const image = run.inputs[input];
  const test = mode === 'comparison' || mode === 'error';
  page('browse');
  choose('modes', 'mode', mode);
  choose('inputs', 'i', test ? -1 : input);
  choose('targets', 'i', test ? target : -1);
  for (const id of ['photo', 'comparison', 'error']) $(id).hidden = mode !== id;
  $('viewport').hidden = $('tools').hidden = mode !== 'mesh';
  viewer?.show(mode === 'mesh');
  showNotice();
  if (mode === 'mesh') {
    loadMesh();
    const count = run.mesh.step ? `抽样 ${fmt(run.mesh.count)} 面` : '全量网格';
    $('caption').textContent = `${count}  ·  3 帧均值`;
  } else if (mode === 'photo') {
    $('photo').querySelector('img').src = src(image.image);
    $('caption').textContent = `输入帧 ${image.index}  ·  3 帧均值`;
  } else if (mode === 'comparison') {
    $('gt').src = src(f.gt);
    $('pred').src = src(f.render);
    $('pred-label').textContent = f.coverage === 0 ? '网格未命中' : '网格渲染';
    $('caption').textContent = `测试帧 ${f.index}  ·  单帧指标`;
  } else {
    $('error').querySelector('img').src = src(f.error);
    $('caption').textContent = `测试帧 ${f.index}  ·  RGB 绝对误差均值 × 4`;
  }
  metrics(test ? f : run);
  history.replaceState(null, '', `#${scene.id}/${run.variant}/${mode}/${test ? target : input}`);
}

function thumbs(list, field) {
  return list.map((item, i) => {
    const text = field === 'gt' && run.variant === 'extrapolate' ? ['近', '中', '远'][i] : '';
    return `<button data-i="${i}" title="${field === 'gt' ? '测试' : '输入'}帧 ${item.index}">
      <img src="${src(item[field])}" alt=""><span>${text} ${item.index}</span></button>`;
  }).join('');
}
function select(next, variant, view, index) {
  const previous = scene;
  scene = next;
  run = scene.cases.find(c => c.variant === variant) || scene.cases[0];
  mode = modes.includes(view) ? view : 'mesh';
  const test = ['comparison', 'error'].includes(mode);
  input = !test && run.inputs[index] ? index : Math.floor((run.inputs.length - 1) / 2);
  target = test && run.frames[index] ? index : 0;
  $('title').textContent = scene.name;
  $('identity').textContent = scene.id;
  choose('list', 'id', scene.id);
  $('variants').innerHTML = scene.cases.map(c => `<button data-variant="${c.variant}"
    aria-pressed="${run === c}">${labels[c.variant]}</button>`).join('');
  $('inputs').innerHTML = thumbs(run.inputs, 'image');
  $('targets').innerHTML = thumbs(run.frames, 'gt');
  $('n-input').textContent = run.inputs.length;
  $('n-target').textContent = run.frames.length;
  $('test-type').textContent = variant === 'extrapolate' ? '范围外' : '范围内';
  $('span').textContent = `跨度 ${run.span} 帧 · 转角 ${run.turn.toFixed(1)}°`;
  closeLibrary();
  if (previous !== scene) $('split').value = 50;
  $('split').oninput();
  update();
  if (loaded === run.mesh.file) viewer.focus(run.inputs[input]);
  const tile = $('inputs').children[input];
  $('inputs').scrollLeft = test ? 0 : tile.offsetLeft - $('inputs').clientWidth / 2 + tile.clientWidth / 2;
}

$('variants').onclick = e => {
  const variant = e.target.closest('button')?.dataset.variant;
  if (!variant || variant === run.variant) return;
  const view = scene.cases.length === 2 ? 'comparison' : mode;
  select(scene, variant, view, ['comparison', 'error'].includes(view) ? target : undefined);
};
$('modes').onclick = e => {
  const view = e.target.closest('button')?.dataset.mode;
  if (!view) return;
  mode = view;
  update();
};
$('inputs').onclick = e => {
  const button = e.target.closest('button');
  if (!button) return;
  input = Number(button.dataset.i);
  if (mode !== 'mesh') mode = 'photo';
  update();
  viewer?.focus(run.inputs[input]);
};
$('targets').onclick = e => {
  const button = e.target.closest('button');
  if (!button) return;
  target = Number(button.dataset.i);
  if (mode !== 'error') mode = 'comparison';
  update();
};
$('split').oninput = () => $('comparison').style.setProperty('--pos', `${$('split').value}%`);
$('home').onclick = () => viewer?.focus(run.inputs[input]);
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
    ['输入帧', run.inputs.map(i => i.index).join(', ')],
    ['测试帧', run.frames.map(i => i.index).join(', ')],
    ['最近输入距离（归一化）', run.frames.map(i => i.distance.toFixed(3)).join(', ')],
    ['平均旋转误差', `${run.rotation.toFixed(3)}°`],
    ['平均平移误差（归一化）', run.translation.toFixed(4)],
    ['候选面 / 后处理面', `${fmt(run.candidates)} / ${fmt(run.faces)}`],
    ['边界边占比 / 共享边', `${pc(run.boundary)} / ${fmt(run.shared)}`],
    ['编码 / 网格构建计时', `${run.time.toFixed(3)} s / ${run.export.toFixed(3)} s`],
  ];
  $('detail').innerHTML = `<p>${scene.name} · ${labels[run.variant]}</p>
    <dl>${rows.map(([name, value]) => `<dt>${name}</dt><dd>${value}</dd>`).join('')}</dl>
    <p>相机中心按输入视角间的最大距离归一化。测试图由完整网格在真实相机位姿下渲染，采用 Open3D 最近命中和 2 倍超采样。</p>
    ${run.mesh.step ? '<p>在线三维预览优先保留输入相机可见的面片，可能出现额外空隙。图像经过压缩，分数与误差图使用原始像素。</p>' : ''}
    <p>命中率只反映视线是否碰到面片。边界边按顶点索引统计，不能换算成图像空洞比例。</p>`;
  document.querySelector('dialog').showModal();
};
$('dismiss').onclick = () => document.querySelector('dialog').close();
$('browse').onclick = () => {
  const [tab, id] = location.hash.slice(1).split('/');
  if (['ablation', 'zpressor'].includes(tab) && id) {
    location.hash = `${id}/dense/mesh/2`;
  } else if (run) update();
  else if (scenes) select(scenes[0]);
};
$('analysis').onclick = () => {
  if (!scenes) return;
  page('analysis');
  history.replaceState(null, '', '#results');
};
$('experiments').onclick = () => {
  if (!scenes || !$('study').hidden) return;
  const current = scene?.cases.length === 3 && !document.querySelector('main').hidden;
  location.hash = current ? `ablation/${scene.id}/${run.frames[target].index}` : 'ablation';
};

function navigate() {
  if (!scenes) return;
  const [id, variant, view, index, config] = location.hash.slice(1).split('/');
  if (id === 'results') return $('analysis').click();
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
  select(next, variant, view, Number(index));
  $('list').querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest' });
}

try {
  const response = await fetch('scenes.json');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  scenes = await response.json();
  scenes.sort((a, b) => Number(b.id === defaultId) - Number(a.id === defaultId));
  library();
  $('results').innerHTML = results(scenes, !$('experiments').hidden);
  navigate();
  window.addEventListener('hashchange', navigate);
} catch (error) {
  console.error(error);
  showNotice('场景加载失败，请检查本地数据或网络连接');
}
