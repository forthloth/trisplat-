import * as THREE from 'three';

// Keep two static RGBA32UI texels per splat. Only the order changes on rotation.
const vertexShader = `
  uniform highp usampler2D splats;
  uniform highp usampler2D order;
  uniform vec4 viewport;
  uniform float nearClip;
  out vec2 offset;
  flat out vec4 rgba;
  void main() {
    int width = textureSize(order, 0).x;
    ivec2 slot = ivec2(int(position.z), gl_InstanceID);
    int id = int(texelFetch(order, slot, 0).r);
    ivec2 address = ivec2(2 * (id % width), id / width);
    uvec4 data = texelFetch(splats, address, 0);
    vec3 center = (modelViewMatrix * vec4(uintBitsToFloat(data.xyz), 1.)).xyz;
    float depth = -center.z;
    if (depth <= nearClip) {
      gl_Position = vec4(2., 2., 2., 1.);
      return;
    }

    uvec3 packedL = texelFetch(splats, address + ivec2(1, 0), 0).xyz;
    vec2 a = unpackHalf2x16(packedL.x);
    vec2 b = unpackHalf2x16(packedL.y);
    vec2 c = unpackHalf2x16(packedL.z);
    mat3 L = mat3(modelViewMatrix) * mat3(a.x, a.y, b.y, 0., b.x, c.x, 0., 0., c.y);

    // Project the 3D Cholesky factor with the perspective Jacobian. Three looks down -Z.
    vec2 proj = vec2(projectionMatrix[0][0], projectionMatrix[1][1]);
    vec2 focal = .5 * viewport.zw * proj;
    vec2 slope = clamp(center.xy / depth, -1.3 / proj, 1.3 / proj);
    vec3 x = (vec3(1., 0., slope.x) * L) * (focal.x / depth);
    vec3 y = (vec3(0., 1., slope.y) * L) * (focal.y / depth);
    float scale = min(viewport.z, viewport.w) / 224.;
    float blur = .3 * scale * scale;
    float xx = sqrt(dot(x, x) + blur);
    float yx = dot(x, y) / xx;
    float yy = sqrt(max(blur, dot(y, y) + blur - yx * yx));

    rgba = vec4((uvec4(data.w) >> uvec4(0, 8, 16, 24)) & 255u) / 255.;
    float radius = sqrt(2. * log(max(1., 255. * rgba.a)));
    offset = position.xy * radius;
    vec2 shift = mat2(xx, yx, 0., yy) * offset;
    gl_Position = projectionMatrix * vec4(center, 1.);
    gl_Position.xy += 2. * shift * gl_Position.w / viewport.zw;
  }
`;

const fragmentShader = `
  in vec2 offset;
  flat in vec4 rgba;
  out vec4 color;
  void main() {
    float alpha = rgba.a * exp(-.5 * dot(offset, offset));
    if (alpha < 1. / 255.) discard;
    color = vec4(rgba.rgb, min(.99, alpha));
  }
`;

function fitSphere(xyz, n) {
  // Extreme background depths should not shrink the foreground to a dot.
  const box = new THREE.Box3();
  const sample = new Float32Array(Math.min(4096, n));
  for (let axis = 0; axis < 3; axis++) {
    for (let i = 0; i < sample.length; i++) {
      sample[i] = xyz[8 * Math.floor(i * n / sample.length) + axis];
    }
    sample.sort();
    const trim = Math.floor(sample.length * .05);
    box.min.setComponent(axis, sample[trim]);
    box.max.setComponent(axis, sample[sample.length - 1 - trim]);
  }
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  sphere.radius = Math.max(.1, sphere.radius);
  return sphere;
}

function depthSorter(xyz, n, order) {
  const depth = new Float32Array(n);
  const keys = new Uint32Array(depth.buffer);
  const scratch = new Uint32Array(n);
  const low = new Uint32Array(65536), high = new Uint32Array(65536);
  const last = new THREE.Vector3();
  const matrix = new THREE.Matrix4();
  return (camera, mesh) => {
    const m = matrix.multiplyMatrices(camera.matrixWorldInverse, mesh.matrixWorld).elements;
    const x = m[2], y = m[6], z = m[10];
    if (x === last.x && y === last.y && z === last.z) return;
    last.set(x, y, z);
    low.fill(0);
    high.fill(0);
    // Two stable radix passes on signed float depths, most negative (farthest) first.
    for (let i = 0, j = 0; i < n; i++, j += 8) {
      depth[i] = x * xyz[j] + y * xyz[j + 1] + z * xyz[j + 2];
      const bits = keys[i];
      const key = keys[i] = bits ^ ((bits >> 31) | 0x80000000);
      low[key & 65535]++;
      high[key >>> 16]++;
    }
    for (let i = 1; i < low.length; i++) {
      low[i] += low[i - 1];
      high[i] += high[i - 1];
    }
    for (let i = n - 1; i >= 0; i--) scratch[--low[keys[i] & 65535]] = i;
    const indices = order.image.data;
    for (let i = n - 1; i >= 0; i--) {
      const id = scratch[i];
      indices[--high[keys[id] >>> 16]] = id;
    }
    order.needsUpdate = true;
  };
}

export function decodeSplats(info, bytes) {
  const { count: n, low, step } = info;
  if (!(n > 0) || bytes.byteLength !== 22 * n) throw new Error('高斯文件不完整');
  const width = Math.min(1024, n), height = Math.ceil(n / width);
  const source = new Uint16Array(bytes);
  const pair = i => source[i] | (source[i + 1] << 16);
  const packed = new Uint32Array(width * height * 8);
  const xyz = new Float32Array(packed.buffer);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) {
      xyz[8 * i + k] = low[k] + step[k] * source[3 * i + k];
      packed[8 * i + 4 + k] = pair(3 * n + 6 * i + 2 * k);
    }
    packed[8 * i + 3] = pair(9 * n + 2 * i);
  }
  const splats = new THREE.DataTexture(packed, width * 2, height, THREE.RGBAIntegerFormat, THREE.UnsignedIntType);
  const order = new THREE.DataTexture(new Uint32Array(width * height), width, height,
    THREE.RedIntegerFormat, THREE.UnsignedIntType);
  order.image.data.fill(n, n); // Pad the last row with a zero-opacity texel.
  splats.needsUpdate = true;
  // One instance per texture row keeps draw overhead low on software WebGL.
  const geometry = new THREE.InstancedBufferGeometry();
  const vertices = [], indices = [];
  for (let i = 0; i < width; i++) {
    vertices.push(-1, -1, i, 1, -1, i, 1, 1, i, -1, 1, i);
    const a = 4 * i;
    indices.push(a, a + 1, a + 2, a, a + 2, a + 3);
  }
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  geometry.instanceCount = height;
  geometry.boundingSphere = fitSphere(xyz, n);
  const viewport = new THREE.Vector4();
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader, fragmentShader,
    uniforms: { splats: { value: splats }, order: { value: order },
      viewport: { value: viewport }, nearClip: { value: info.clip ?? 0 } },
    transparent: true, depthWrite: false, depthTest: false, toneMapped: false,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  const sort = depthSorter(xyz, n, order);
  mesh.onBeforeRender = (renderer, scene, camera) => {
    renderer.getCurrentViewport(viewport);
    sort(camera, mesh);
  };
  mesh.userData.dispose = () => { splats.dispose(); order.dispose(); };
  return mesh;
}
