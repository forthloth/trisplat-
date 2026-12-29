export function createZoom(stage, onChange) {
  let surface, images = [], scale = 1, x = 0, y = 0;
  const pointers = new Map();
  function draw() {
    if (!surface) return;
    surface.style.cursor = scale === 1 ? 'zoom-in' : pointers.size ? 'grabbing' : 'grab';
    const transform = `translate(${x * 100}%, ${y * 100}%) scale(${scale})`;
    for (const image of images) image.style.transform = transform;
  }

  // Keep the same image point under the moving cursor or the midpoint of a pinch.
  function move(next, fromX = 0, fromY = 0, toX = fromX, toY = fromY) {
    next = Math.max(1, Math.min(8, next));
    const edge = (next - 1) / 2;
    const clamp = t => Math.max(-edge, Math.min(edge, t));
    x = clamp(toX + (x - fromX) * next / scale);
    y = clamp(toY + (y - fromY) * next / scale);
    const changed = next !== scale;
    scale = next;
    draw();
    if (changed) onChange(scale);
  }
  function position(event) {
    const rect = surface.getBoundingClientRect();
    return [(event.clientX - rect.left) / rect.width - 0.5, (event.clientY - rect.top) / rect.height - 0.5];
  }
  function gesture() {
    const [[ax, ay], b] = pointers.values();
    if (!b) return [ax, ay, 1];
    const [bx, by] = b;
    return [(ax + bx) / 2, (ay + by) / 2, Math.max(0.01, Math.hypot(ax - bx, ay - by))];
  }
  const within = e => surface?.contains(e.target) && !e.target.closest('[data-split],button,input');
  stage.addEventListener('wheel', e => {
    if (!within(e)) return;
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? surface.clientHeight : 1;
    move(scale * Math.exp(-e.deltaY * unit * 0.002), ...position(e));
  }, { passive: false });
  stage.addEventListener('dblclick', e => {
    if (within(e)) move(scale === 1 ? 2 : 1, ...position(e));
  });
  stage.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !within(e) || pointers.size >= 2) return;
    surface.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, position(e));
    draw();
  });
  stage.addEventListener('pointermove', e => {
    if (!pointers.has(e.pointerId)) return;
    const [a, b, before] = gesture();
    pointers.set(e.pointerId, position(e));
    const [c, d, after] = gesture();
    move(scale * after / before, a, b, c, d);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    stage.addEventListener(type, e => {
      if (pointers.delete(e.pointerId)) draw();
    });
  }
  onChange(scale);
  return {
    set(next, layers = []) {
      if (surface !== next) pointers.clear();
      surface = next;
      images = layers;
      if (!surface) return;
      surface.style.touchAction = 'none';
      surface.style.userSelect = 'none';
      for (const image of images) image.draggable = false;
      draw();
    },
    reset() { move(1); },
    zoom(factor) { move(scale * factor); },
  };
}
