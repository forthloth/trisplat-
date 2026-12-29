import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { decodeSplats } from './splats.js';

const linear = Array.from({ length: 256 }, (_, i) =>
  new THREE.Color().setRGB(i / 255, 0, 0, THREE.SRGBColorSpace).r);

async function unzip(file, signal) {
  const res = await fetch(`data/${file}`, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const bytes = await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  signal.throwIfAborted();
  return bytes;
}

async function decode(info, signal) {
  const n = info.count;
  const [bytes, appearance] = await Promise.all([
    unzip(info.geometryFile || info.file, signal),
    info.geometryFile ? unzip(info.file, signal) : null,
  ]);
  if (appearance) {
    if (bytes.byteLength !== 22 * n || appearance.byteLength !== 3 * n) throw new Error('高斯颜色文件不完整');
    const rgba = new Uint8Array(bytes, 18 * n), rgb = new Uint8Array(appearance);
    for (let i = 0; i < n; ++i) {
      for (let j = 0; j < 3; ++j) rgba[4 * i + j] = rgb[3 * i + j];
    }
  }
  if (info.clip !== undefined) return decodeSplats(info, bytes);
  const colorsAt = (info.step ? 18 : 36) * n;
  const end = colorsAt + (info.vertexColors ? 9 : 3) * n;
  const restored = info.restored || 0;
  if (bytes.byteLength !== end + 40 * restored) throw new Error('网格文件不完整');
  let positions;
  if (info.step) {
    // Unshuffle the 18 byte planes. Each face uses one anchor and two offsets.
    const data = new Uint8Array(bytes);
    positions = new Float32Array(9 * n);
    const anchor = [0, 0, 0];
    for (let i = 0; i < n; ++i) {
      for (let j = 0; j < 9; ++j) {
        const k = j % 3;
        const idx = i + 2 * j * n;
        const q = (anchor[k] + data[idx] + 256 * data[idx + n]) & 65535;
        if (j < 3) anchor[k] = q;
        positions[9 * i + j] = info.low[k] + info.step[k] * q;
      }
    }
    const tail = new DataView(bytes, end);
    for (let i = 0; i < restored; ++i) {
      const face = tail.getUint32(i * 4, true);
      for (let j = 0; j < 9; ++j) {
        positions[9 * face + j] = tail.getFloat32(4 * (restored + i * 9 + j), true);
      }
    }
  } else {
    positions = new Float32Array(bytes, 0, n * 9);
  }
  const rgb = new Uint8Array(bytes, colorsAt);
  const colors = new Float32Array(9 * n);
  for (let i = 0; i < colors.length; ++i) {
    colors[i] = linear[rgb[info.vertexColors ? i : Math.floor(i / 9) * 3 + i % 3]];
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeBoundingSphere();
  return new THREE.Mesh(geometry,
    new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
}

function trajectory(inputs) {
  const lines = [];
  let last;
  for (const { pose, fy } of inputs) {
    const matrix = new THREE.Matrix4().set(...pose.flat());
    const center = new THREE.Vector3().setFromMatrixPosition(matrix);
    if (last) lines.push(last, center);
    last = center;
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) =>
      new THREE.Vector3(x * 0.045 / fy, y * 0.045 / fy, 0.09).applyMatrix4(matrix));
    corners.forEach((v, j) => lines.push(center, v, v, corners[(j + 1) % 4]));
  }
  return new THREE.BufferGeometry().setFromPoints(lines);
}

export function createViewer(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(54, 1, 0.005, 500);
  camera.up.set(0, -1, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.autoRotateSpeed = 1.4;
  const tracks = [0x66ffcf, 0xffc56b].map(color => {
    const track = new THREE.LineSegments(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color, depthTest: false, depthWrite: false, transparent: true }));
    track.visible = false;
    track.renderOrder = 2;
    scene.add(track);
    return track;
  });
  let object, reference, request, active = true, rotating = false, frame, wire = false, split = .5;
  let focusFocal;
  const draw = () => {
    if (!active || !object) return;
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    // Scissor both passes without changing the projection or the virtual camera.
    const edge = Math.round(split * w);
    if (reference) {
      renderer.setScissorTest(true);
      renderer.setScissor(0, 0, edge, h);
      object.visible = false;
      reference.visible = true;
      renderer.setClearColor(0, reference.isSplat ? 1 : 0);
      renderer.render(scene, camera);
      renderer.setScissor(edge, 0, w - edge, h);
      reference.visible = false;
      object.visible = true;
    }
    renderer.setClearColor(0, object.isSplat ? 1 : 0);
    renderer.render(scene, camera);
    renderer.setScissorTest(false);
  };
  controls.addEventListener('change', draw);
  function projection() {
    camera.fov = focusFocal ? THREE.MathUtils.radToDeg(
      2 * Math.atan(0.5 / focusFocal / Math.min(1, camera.aspect))) : 52;
    camera.updateProjectionMatrix();
  }
  const resize = () => {
    if (!container.clientWidth || !container.clientHeight) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    projection();
    renderer.setSize(container.clientWidth, container.clientHeight, false);
    draw();
  };
  new ResizeObserver(resize).observe(container);
  resize();
  function spin(value) {
    rotating = value;
    cancelAnimationFrame(frame);
    controls.autoRotate = value && active;
    function tick() {
      controls.update();
      frame = requestAnimationFrame(tick);
    }
    if (controls.autoRotate) tick();
  }
  function focus(input) {
    if (!object) return;
    const pose = new THREE.Matrix4().set(...input.pose.flat());
    const forward = new THREE.Vector3(0, 0, 1).transformDirection(pose);
    camera.position.setFromMatrixPosition(pose);
    const bound = object.geometry.boundingSphere.clone().applyMatrix4(object.matrixWorld);
    const dist = Math.max(0.2, bound.center.clone().sub(camera.position).dot(forward));
    controls.target.copy(camera.position).addScaledVector(forward, dist);
    camera.up.set(0, -1, 0).transformDirection(pose);
    focusFocal = input.fy;
    projection();
    controls.update();
    draw();
  }
  function fit() {
    if (!object) return;
    const sphere = object.geometry.boundingSphere.clone().applyMatrix4(object.matrixWorld);
    const radius = sphere.radius;
    controls.target.copy(sphere.center);
    camera.position.copy(sphere.center).addScaledVector(
      new THREE.Vector3(-0.65, -0.5, -1).normalize(), 2.45 * radius / Math.min(1, camera.aspect));
    camera.up.set(0, -1, 0);
    focusFocal = null;
    projection();
    controls.update();
    draw();
  }
  function dispose(mesh) {
    if (!mesh) return;
    scene.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.dispose();
    mesh.userData.dispose?.();
  }
  function toggleWire(value) {
    wire = value;
    for (const model of [object, reference]) {
      if (model && !model.isSplat) model.material.wireframe = wire;
    }
    draw();
  }
  return {
    focus, spin, fit, toggleWire,
    setSplit(value) { split = value; if (reference) draw(); },
    toggleCameras(value) { tracks.forEach(t => { t.visible = value; }); draw(); },
    show(value) {
      if (value === active) return;
      active = value;
      spin(rotating);
      if (value) resize();
    },
    async load({ primary, left, scale, inputs, targets }) {
      request?.abort();
      const current = request = new AbortController();
      const existing = [object, reference].filter(Boolean);
      const added = [];
      const get = async info => {
        if (!info) return;
        const cached = existing.find(m => m.name === info.file);
        if (cached) return cached;
        const model = await decode(info, current.signal);
        model.name = info.file;
        model.isSplat = info.clip !== undefined;
        added.push(model);
        return model;
      };
      try {
        const models = await Promise.all([get(primary), get(left)]);
        current.signal.throwIfAborted();
        for (const old of existing) if (!models.includes(old)) dispose(old);
        [object, reference] = models;
        for (const model of models.filter(Boolean)) {
          if (!model.isSplat) model.scale.setScalar(1 / scale);
          model.updateMatrixWorld();
          model.visible = true;
          if (!model.parent) scene.add(model);
        }
        [inputs, targets].forEach((frames, i) => {
          tracks[i].geometry.dispose();
          tracks[i].geometry = trajectory(frames);
        });
        toggleWire(wire);
        return true;
      } catch (error) {
        current.abort();
        added.forEach(dispose);
        throw error;
      }
    },
  };
}
