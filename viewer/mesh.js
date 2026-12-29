import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const linear = Array.from({ length: 256 }, (_, i) =>
  new THREE.Color().setRGB(i / 255, 0, 0, THREE.SRGBColorSpace).r);

async function decode(info, signal) {
  const res = await fetch(`data/${info.file}`, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const bytes = await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const n = info.count;
  const colorsAt = (info.step ? 18 : 36) * n;
  const end = colorsAt + 3 * n;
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
  for (let i = 0; i < colors.length; ++i) colors[i] = linear[rgb[Math.floor(i / 9) * 3 + i % 3]];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeBoundingSphere();
  return geometry;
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
  const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  const cameras = new THREE.LineSegments(new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x66ffcf, depthTest: false }));
  cameras.visible = false;
  cameras.renderOrder = 2;
  scene.add(cameras);

  let object, request, active = true, rotating = false, frame;
  const draw = () => {
    if (active && object) renderer.render(scene, camera);
  };
  controls.addEventListener('change', draw);
  const resize = () => {
    if (!container.clientWidth || !container.clientHeight) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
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
    const bound = object.geometry.boundingSphere;
    const dist = Math.max(0.2, bound.center.clone().sub(camera.position).dot(forward));
    controls.target.copy(camera.position).addScaledVector(forward, dist);
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(0.5 / input.fy / Math.min(1, camera.aspect)));
    camera.updateProjectionMatrix();
    controls.update();
    draw();
  }
  function fit() {
    if (!object) return;
    const sphere = object.geometry.boundingSphere;
    const radius = sphere.radius;
    controls.target.copy(sphere.center);
    camera.position.copy(sphere.center).addScaledVector(
      new THREE.Vector3(-0.65, -0.5, -1).normalize(), 2.45 * radius / Math.min(1, camera.aspect));
    camera.fov = 52;
    camera.updateProjectionMatrix();
    controls.update();
    draw();
  }
  return {
    focus, spin, fit,
    toggleWire(value) { material.wireframe = value; draw(); },
    toggleCameras(value) { cameras.visible = value; draw(); },
    show(value) {
      active = value;
      spin(rotating);
      if (value) resize();
    },
    async load(run) {
      request?.abort();
      const current = request = new AbortController();
      if (object) {
        scene.remove(object);
        object.geometry.dispose();
        object = null;
        renderer.clear();
      }
      const geometry = await decode(run.mesh, current.signal);
      if (current.signal.aborted) {
        geometry.dispose();
        return false;
      }
      object = new THREE.Mesh(geometry, material);
      cameras.geometry.dispose();
      cameras.geometry = trajectory(run.inputs);
      scene.add(object);
      return true;
    },
  };
}
