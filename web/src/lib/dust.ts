// Keep the animation out of React. The pointer handler only records the latest impulse.
interface Breeze {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

function mote(width: number, height: number) {
  return {
    x: Math.random() * width, y: Math.random() * height,
    phase: Math.random() * Math.PI * 2, rate: .17 + Math.random() * .25,
    size: .6 + Math.random() ** 3 * .95,
    dx: 0, dy: 0, vx: 0, vy: 0,
  };
}

type Mote = ReturnType<typeof mote>;

function displace(point: Mote, breeze: Breeze, x: number, y: number, dt: number) {
  const rx = x - breeze.x;
  const ry = y - breeze.y;
  const weight = Math.max(0, 1 - (rx * rx + ry * ry) / (138 * 138)) ** 2;
  if (!weight && !point.vx && !point.vy) return;
  point.vx += ((weight * breeze.dx - point.dx) * 144 - 19 * point.vx) * dt;
  point.vy += ((weight * breeze.dy - point.dy) * 144 - 19 * point.vy) * dt;
  point.dx += point.vx * dt;
  point.dy += point.vy * dt;
  if (!weight && Math.abs(point.vx) + Math.abs(point.vy) + Math.abs(point.dx) + Math.abs(point.dy) < .01) {
    point.dx = point.dy = point.vx = point.vy = 0;
  }
}

/** Draw drifting orange grains behind the page. Return a cleanup function.
 * @example const stop = mountDust(document.querySelector("canvas"))
 */
export function mountDust(canvas: HTMLCanvasElement | null) {
  const ctx = canvas?.getContext("2d");
  if (!canvas || !ctx) return;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  const breeze: Breeze = { x: -200, y: -200, dx: 0, dy: 0 };
  const inks = ["#ee812736", "#d9642245", "#e16e294f"];
  let grains: Mote[] = [];
  let frame = 0;
  let last = 0;
  let time = 0;

  const move = (event: PointerEvent) => {
    if (still.matches || event.pointerType === "touch") return;
    breeze.x = event.clientX;
    breeze.y = event.clientY;
    breeze.dx = Math.max(-29, Math.min(29, breeze.dx + event.movementX * .55));
    breeze.dy = Math.max(-29, Math.min(29, breeze.dy + event.movementY * .55));
  };
  const draw = (dt: number) => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    time += dt;
    for (const [index, ink] of inks.entries()) {
      ctx.fillStyle = ink;
      for (let i = index; i < grains.length; i += inks.length) {
        const grain = grains[i];
        const angle = grain.phase + time * grain.rate;
        const x = grain.x + 5 * Math.sin(angle);
        const y = grain.y + 4 * Math.cos(angle * .83);
        displace(grain, breeze, x, y, dt);
        ctx.fillRect(x + grain.dx, y + grain.dy, grain.size, grain.size);
      }
    }
    breeze.dx *= Math.exp(-6 * dt);
    breeze.dy *= Math.exp(-6 * dt);
  };
  const tick = (now: number) => {
    const interval = Math.abs(breeze.dx) + Math.abs(breeze.dy) > .2 ? 15 : 32;
    if (now - last >= interval) {
      draw(Math.min((now - last) / 1000, .04));
      last = now;
    }
    frame = requestAnimationFrame(tick);
  };
  const refresh = () => {
    cancelAnimationFrame(frame);
    if (document.hidden) return;
    draw(0);
    last = performance.now();
    if (!still.matches) frame = requestAnimationFrame(tick);
  };
  const resize = () => {
    const { clientWidth: width, clientHeight: height } = canvas;
    const area = Math.max(1, width * height);
    const scale = Math.min(devicePixelRatio, 2, Math.sqrt(4_000_000 / area));
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    grains = Array.from({ length: Math.min(6500, area / 240) }, () => mote(width, height));
    refresh();
  };
  resize();
  window.addEventListener("resize", resize);
  window.addEventListener("pointermove", move, { passive: true });
  document.addEventListener("visibilitychange", refresh);
  still.addEventListener("change", refresh);
  return () => {
    cancelAnimationFrame(frame);
    window.removeEventListener("resize", resize);
    window.removeEventListener("pointermove", move);
    document.removeEventListener("visibilitychange", refresh);
    still.removeEventListener("change", refresh);
  };
}
