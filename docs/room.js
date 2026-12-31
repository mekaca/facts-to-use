"use strict";
// Small helpers shared by the rooms. No dependencies.
const $ = (q, el = document) => el.querySelector(q), $$ = (q, el = document) => [...el.querySelectorAll(q)];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), lerp = (a, b, t) => a + (b - a) * t, TAU = Math.PI * 2;
const ease = { io: t => t < .5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2, out: t => 1 - (1 - t) ** 3, in: t => t * t * t, line: t => t,
  back: t => 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2, bounce: t => { const n = 7.5625, d = 2.75; return t < 1 / d ? n * t * t : t < 2 / d ? n * (t -= 1.5 / d) * t + .75 : t < 2.5 / d ? n * (t -= 2.25 / d) * t + .9375 : n * (t -= 2.625 / d) * t + .984375; } };
const wait = ms => new Promise(r => setTimeout(r, calm ? Math.min(ms, 80) : ms));

function random(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function shuffled(list, rand = Math.random) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
const pick = (list, rand = Math.random) => list[Math.floor(rand() * list.length)];

// Elements: make("p", {class: "x", onclick}, "text", child). Tags with a leading ":" are SVG.
function make(tag, props = {}, ...kids) {
  const e = tag[0] === ":" ? document.createElementNS("http://www.w3.org/2000/svg", tag.slice(1)) : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") for (const [a, b] of Object.entries(v)) e.style.setProperty(a, b);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter(x => x !== null && x !== undefined && x !== false));
  return e;
}

// One value from 0 to 1 over ms. Awaitable; .stop() ends it where it is.
function tween(ms, run, by = ease.io) {
  let live = true, end;
  const p = new Promise(r => end = r);
  if (calm) { run(1); end(true); } else {
    let t0;
    const step = now => { if (!live) return end(false); t0 ??= now; const t = clamp((now - t0) / ms); run(by(t)); t < 1 ? requestAnimationFrame(step) : end(true); };
    requestAnimationFrame(step);
  }
  p.stop = () => { live = false; };
  return p;
}

// Runs every frame while the element is on screen: run(seconds since last frame, seconds in total).
function every(el, run) {
  let on = false, id = 0, last = 0, total = 0;
  const step = now => { const dt = Math.min(.05, (now - last) / 1000 || .016); last = now; total += dt; run(dt, total); id = on ? requestAnimationFrame(step) : 0; };
  new IntersectionObserver(([e]) => { on = e.isIntersecting; if (on && !id) { last = performance.now(); id = requestAnimationFrame(step); } }, { rootMargin: "60px" }).observe(el);
}

// A canvas in CSS pixels: size(w, h) is called at the start and whenever the box changes.
// Where the title and the text stand on a drawing, so that no star shines through a letter.
function words(canvas) {
  let lines = []; const find = () => { const o = canvas.getBoundingClientRect(); lines = $$(".head h1, .head .lure").flatMap(e => { const q = document.createRange(); q.selectNodeContents(e); return [...q.getClientRects()].map(r => [r.left - o.left - 5, r.right - o.left + 5, r.top - o.top - 2, r.bottom - o.top + 2]); }); };
  find(); document.fonts.ready.then(find); addEventListener("resize", find); return (x, y) => lines.some(([a, b, c, d]) => x > a && x < b && y > c && y < d);
}
function sheet(canvas, size) {
  const c = canvas.getContext("2d"), s = { c, w: 0, h: 0 };
  const fit = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight, d = Math.min(2, devicePixelRatio || 1);
    if (!w || (w === s.w && h === s.h)) return;
    canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); c.setTransform(d, 0, 0, d, 0, 0); s.w = w; s.h = h; size?.(w, h);
  };
  new ResizeObserver(fit).observe(canvas); fit();
  return s;
}

// Dragging with mouse, finger or pen. Handlers get {x, y} in client pixels and the distance since the start.
function grab(el, { start, move, end }) {
  el.style.touchAction = "none";
  el.addEventListener("pointerdown", e => {
    if (e.button) return;
    if (start?.({ x: e.clientX, y: e.clientY, target: e.target }) === false) return;
    e.preventDefault(); try { el.setPointerCapture(e.pointerId); } catch {}
    const x0 = e.clientX, y0 = e.clientY;
    const m = v => move?.({ x: v.clientX, y: v.clientY, dx: v.clientX - x0, dy: v.clientY - y0 });
    const u = v => { el.removeEventListener("pointermove", m); el.removeEventListener("pointerup", u); el.removeEventListener("pointercancel", u); end?.({ x: v.clientX, y: v.clientY, dx: v.clientX - x0, dy: v.clientY - y0, tap: Math.hypot(v.clientX - x0, v.clientY - y0) < 6 }); };
    el.addEventListener("pointermove", m); el.addEventListener("pointerup", u); el.addEventListener("pointercancel", u);
  });
}
const arrows = (el, run) => el.addEventListener("keydown", e => { const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (d) { e.preventDefault(); run(d, e); } });

// Where a client point falls inside an SVG, in its own units.
const inside = (svg, x, y) => { const p = new DOMPoint(x, y).matrixTransform(svg.getScreenCTM().inverse()); return [p.x, p.y]; };

async function records(url = "data.json") {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// The scene shows itself until somebody touches it. attract(async live => {...}) should return as soon as live() is false.
const touched = new Promise(r => { for (const k of ["pointerdown", "keydown"]) addEventListener(k, e => { if (e.target.closest?.(".scene") && e.key !== "Tab") r(); }, { capture: true }); });
async function attract(run, after = 1600) {
  let on = true; touched.then(() => { on = false; });
  await wait(after);
  while (on && !calm) { await run(() => on); if (on) await wait(1200); }
}

// Sounds are off until asked for, and made on the spot.
const sound = {
  on: false, ctx: null,
  play(kind, v = 1) {
    if (!this.on) return;
    const a = this.ctx, t = a.currentTime, out = a.createGain(); out.connect(a.destination);
    const osc = (type, f0, f1, len, g) => { const o = a.createOscillator(), k = a.createGain(); o.type = type; o.frequency.setValueAtTime(f0, t); o.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t + len); k.gain.setValueAtTime(g * v, t); k.gain.exponentialRampToValueAtTime(.0001, t + len); o.connect(k).connect(out); o.start(t); o.stop(t + len); };
    const noise = (len, f, q, g, type = "bandpass") => { const n = a.createBufferSource(), b = a.createBuffer(1, Math.ceil(a.sampleRate * len), a.sampleRate), d = b.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; const w = a.createBiquadFilter(), k = a.createGain(); w.type = type; w.frequency.value = f; w.Q.value = q; k.gain.setValueAtTime(g * v, t); k.gain.exponentialRampToValueAtTime(.0001, t + len); n.buffer = b; n.connect(w).connect(k).connect(out); n.start(t); };
    ({ tick: () => noise(.03, 3200, 3, .5), thud: () => { osc("sine", 150, 45, .22, .5); noise(.06, 300, 1, .4); }, paper: () => noise(.22, 4200, .6, .22), bell: () => { osc("sine", 1320, 1310, 1.2, .16); osc("sine", 2640, 2630, .7, .07); },
      pop: () => osc("sine", 320, 760, .09, .3), wood: () => { osc("triangle", 420, 180, .09, .4); noise(.03, 1400, 2, .4); }, whoosh: () => noise(.5, 700, .8, .3), clank: () => { osc("square", 210, 90, .12, .12); noise(.12, 2400, 4, .4); },
      rock: () => noise(.4, 180, .7, .7, "lowpass"), drip: () => osc("sine", 900, 320, .16, .22), buzz: () => osc("sawtooth", 110, 95, .35, .1), coin: () => { osc("square", 988, 988, .08, .06); setTimeout(() => sound.on && sound.play("coin2"), 80); }, coin2: () => osc("square", 1319, 1319, .3, .06), ting: () => osc("triangle", 1760, 1750, .5, .14) })[kind]?.();
  },
};

addEventListener("DOMContentLoaded", () => {
  const b = $("#sound");
  b?.addEventListener("click", () => { sound.ctx ??= new AudioContext(); sound.ctx.resume(); sound.on = !sound.on; b.setAttribute("aria-pressed", sound.on); b.setAttribute("aria-label", sound.on ? "Turn sound off" : "Turn sound on"); $("path", b).setAttribute("d", b.dataset[sound.on ? "on" : "off"]); sound.play("ting"); });
  // The words below a scene may take more room, but never give it back: the scene above them keeps still.
  const told = $("#told"); let wide = 0, high = 0;
  if (told) new ResizeObserver(() => {
    if (told.offsetWidth !== wide) { wide = told.offsetWidth; high = 0; told.style.minHeight = ""; }
    if (told.offsetHeight > high) { high = told.offsetHeight; told.style.minHeight = high + "px"; }
  }).observe(told);
  // The lamp of a visited room stays on in the house. Kept in this browser only.
  const no = document.body.dataset.room;
  if (no) try { const s = new Set(JSON.parse(localStorage.getItem("rooms") ?? "[]")); s.add(no); localStorage.setItem("rooms", JSON.stringify([...s])); } catch {}
});
