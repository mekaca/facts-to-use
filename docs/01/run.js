"use strict";
// Experiment 01. D: what came out for twelve settings, averaged over ten runs, and the points those runs learned from.
// The network is small enough to learn again here: 100 neurons in a row, each answering to its own stretch of the curve.
const UNITS = 100, PASSES = 200, RATE = .5, GRID = 400, KEEP = [1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 40, 56, 80, 120, 200]
const curve = x => Math.sin(2 * Math.PI * x), width = k => .004 * 75 ** (k / 11), reach = k => width(k) * Math.sqrt(2 * Math.log(10)), CLOSE = .15
const code = (x, w) => Float64Array.from({length: UNITS}, (_, j) => Math.exp(-((x - j / (UNITS - 1)) ** 2) / (2 * w * w)))
const sum = (m, f) => { let s = 0; for (let j = 0; j < UNITS; j++) s += m[j] * f[j]; return s }
const random = s => () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
// Shows the points 200 times in random order; every time the neurons that store a point take over half of the error.
function learn(from, xs, k, rand, grid) {
  const m = Float64Array.from(from), F = xs.map(x => code(x, width(k))), size = F.map(f => sum(f, f)), order = xs.map((_, i) => i), kept = []
  for (let pass = 1; pass <= PASSES; pass++) {
    for (let i = order.length - 1; i; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]] }
    for (const i of order) { const step = RATE * (curve(xs[i]) - sum(m, F[i])) / size[i]; for (let j = 0; j < UNITS; j++) m[j] += step * F[i][j] }
    if (KEEP.includes(pass)) kept.push(grid.map(f => sum(m, f)))
  }
  return [m, kept]
}
// How much of the first half is right: 100% is the whole curve, 0% no better than a flat line.
const right = ys => { let e = 0; for (let i = 0; i < GRID / 2; i++) e += (ys[i] - curve(i / GRID)) ** 2; return Math.max(0, 100 - e / (GRID / 2) * 200) }
const runs = {}
function run(k, i) {
  return runs[[k, i]] ??= (() => {
    const grid = Array.from({length: GRID + 1}, (_, j) => code(j / GRID, width(k))), rand = random(i * 77 + 5), [xa, xb] = D.points[i], flat = new Array(GRID + 1).fill(0)
    const [m, a] = learn(new Float64Array(UNITS), xa, k, rand, grid), [, b] = learn(m, xb, k, rand, grid)
    return {first: [flat, ...a], then: [a[a.length - 1], ...b], before: right(a[a.length - 1]), after: right(b[b.length - 1])}
  })()
}

const units = k => Math.round(D.share[k]), N = D.share.length
let tried = null                       // a setting picked in the chart, once every row is open
const now = r => tried ?? r
const text = r => (i, hidden) => {
  const {k, both} = now(r), {before, after} = run(k, i), was = Math.round(before), is = Math.round(both ? after : before), mean = Math.round((both ? D.both : D.first)[k])
  if (!both) return {lines: [['Learned', 'the first half of the curve'], ['First half now', `<b>${is}% right</b> in this run`]], verdict: [0, `The average of ten runs is ${mean}%.`]}
  if (hidden) return {lines: [['Learned', 'the first half of the curve'], ['Next', 'the second half only'], ['First half then', '<b>?</b>']]}
  const lost = was - is
  return {lines: [['Learned', 'first half, then second'], ['First half now', `<b>${is}% right</b> in this run`]], verdict: [lost > 4 ? 1 : is > 90 ? 0 : 2, `${lost > 4 ? `It was ${was}% before.` : is > 90 ? 'As good as before.' : 'It was no better before.'} The average of ten runs is ${mean}%.`]}
}

const drawing = {
  n: 10, ms: 2700, intro: 1200, who: i => `run ${i + 1} of 10`,
  build(v) {
    const {make, add, set} = v, g = v.g = {}
    make('clipPath').id = 'inside'; g.clip = make('rect', '', v.svg.firstChild)
    g.cones = [0, 1].map(() => make('path', 'cone')); g.half = make('line', 'grid')
    const inside = make('g'); set(inside, {'clip-path': 'url(#inside)'})
    g.loss = make('path', 'loss', inside); g.truth = make('path', 'truth', inside); g.yet = make('path', 'net yet', inside); g.bad = make('path', 'net bad', inside); g.good = make('path', 'net good', inside)
    g.points = Array.from({length: 20}, () => make('circle', 'spot')); g.marks = [0, 1].map(() => make('circle', 'chosen')); g.units = Array.from({length: UNITS}, () => make('circle', 'unit'))
    g.over = make('rect', 'touch')
    g.names = [add('node'), add('node')]; g.subs = [add('under'), add('under')]; g.title = add('node'); g.about = add('under'); g.caption = add('says')
    // The chart: every setting we tried, averaged over ten runs.
    const p = make('g', 'plot'); g.back = make('g', '', p); g.lost = make('path', 'loss', p); g.cur = make('line', 'cur', p)
    g.lines = [make('path', 'ser c2', p), make('path', 'ser c0', p)]; g.dots = [2, 0].map(c => D.share.map(() => make('circle', `pt c${c}`, p))); g.labels = [make('text', 'name', p), make('text', 'name', p)]
    g.values = [make('text', 'val', p), make('text', 'val', p)]; g.ring = make('circle', 'mine', p); g.says = make('text', 'val', p); g.hit = make('rect', 'hit', p); g.knob = make('circle', 'hit', p); set(g.hit, {fill: 'transparent'}); set(g.knob, {fill: 'transparent', r: 26})
    g.grip = add('turn'); set(g.grip, {role: 'slider', 'aria-label': 'Neurons that store each point', 'aria-valuemin': units(0), 'aria-valuemax': units(N - 1)})
    listen(v)
  },
  begin(v) { tried = null; v.marked = [.25, .75].map((x, h) => nearest(D.points[v.i][h], x)) },
  place(v) {
    const {g, W, side, set} = v, H = side ? v.H : single.matches ? 624 : clamp(innerHeight - v.box.getBoundingClientRect().top - scrollY - 20, 500, 624), less = side ? 0 : 624 - H, at = (e, x, y, how = '') => { e.style.cssText = `left:${x}px;top:${y}px;${how}` }
    const w = side ? W * .615 : W, big = side ? Math.max(26, Math.min(40, W * .031)) : 25, head = big * 1.15 + 24, foot = side ? H - 124 : head + 176 - less * .45
    const P = v.P = {x: 0, y: head + 8, w, h: foot - head - 8}, pad = 8, C = v.C = side ? {x: W * .685 + 44, y: head + 24, w: W * .315 - 56, h: foot - head - 24} : {x: 46, y: 424 - less * .45, w: W - 60, h: 136 - less * .55}
    v.X = x => pad + x * (w - 2 * pad); v.Y = y => P.y + P.h / 2 - y * P.h / 2.9; v.cx = k => C.x + 8 + (C.w - 16) * k / (N - 1); v.cy = p => C.y + C.h * (1 - p / 100)
    const name = `font-size:${big}px;line-height:${big * 1.15}px`, strip = v.strip = foot + 14, gap = (w - 2 * pad) / (UNITS - 1)
    for (const h of [0, 1]) { at(g.names[h], v.X(h / 2) + (h ? 12 : 0), 0, name); at(g.subs[h], v.X(h / 2) + (h ? 13 : 1), big * 1.15) }
    at(g.title, side ? W * .685 : 0, side ? 0 : C.y - 76, name); at(g.about, side ? W * .685 + 1 : 0, (side ? 0 : C.y - 76) + big * 1.15)
    at(g.caption, 0, strip + 20, `width:${w - 124}px`); v.stepper.style.cssText = `left:auto;right:${W - w}px;top:${strip + 20}px;align-items:flex-end`
    set(g.clip, {x: -4, y: P.y, width: w + 8, height: P.h}); set(g.over, {x: 0, y: P.y, width: w, height: strip + 10 - P.y}); set(g.half, {x1: v.X(.5), x2: v.X(.5), y1: P.y - (side ? 40 : 34), y2: strip - 8})
    set(g.truth, {d: path(v, Array.from({length: GRID + 1}, (_, i) => curve(i / GRID)), () => true)})
    g.units.forEach((e, j) => set(e, {cx: v.X(j / (UNITS - 1)), cy: strip})); v.gap = gap
    g.back.innerHTML = [0, 50, 100].map(p => `<line class="grid" x1="${C.x}" x2="${C.x + C.w}" y1="${v.cy(p)}" y2="${v.cy(p)}"/><text x="${C.x - 9}" y="${v.cy(p) + 5}" text-anchor="end">${p}%</text>`).join('') + [0, 2, 4, 7, 9, 11].map(k => `<text class="t" data-k="${k}" x="${v.cx(k)}" y="${v.cy(0) + 22}" text-anchor="middle">${units(k)}</text>`).join('') + `<text x="${C.x + C.w}" y="${v.cy(0) + 53}" text-anchor="end">neurons that store each point</text>`
    set(g.hit, {x: C.x - 6, y: C.y - 8, width: C.w + 12, height: C.h + 44}); g.names[0].textContent = 'first half'; g.names[1].textContent = 'second half'; g.title.textContent = 'first half right'; g.about.textContent = 'before and after the second'
    return H
  },
  draw(v) {
    const {g, set, t} = v, {k, both} = now(v.row), r = run(k, v.i), waiting = v.mode === 'wait' && !tried, second = both && !waiting, u = second ? clamp((t - .16) / .84, 0, 1) : t
    const ys = between(second ? r.then : r.first, u), more = second ? clamp(t / .16, 0, 1) : 0, good = i => Math.abs(ys[i] - curve(i / GRID)) < CLOSE, half = GRID / 2, learned = i => i <= half || second
    set(g.good, {d: path(v, ys, i => learned(i) && good(i))}); set(g.bad, {d: path(v, ys, i => learned(i) && !good(i))}); set(g.yet, {d: path(v, ys, i => !learned(i) || i === half)}); g.yet.style.opacity = second ? 0 : 1
    let d = ''; for (let i = 0, open = false; i <= (second ? GRID : half); i++) { if (!good(i)) { if (!open) { open = i; d += 'M' } else d += 'L'; d += p(v, i, ys[i]) } if (open !== false && (good(i) || i === (second ? GRID : half))) { for (let j = good(i) ? i - 1 : i; j >= open; j--) d += 'L' + p(v, j, curve(j / GRID)); d += 'Z'; open = false } }
    set(g.loss, {d: d || 'M0 0'})
    const [xa, xb] = D.points[v.i]; [...xa, ...xb].forEach((x, i) => { const on = i < 10 || more * 10 > i - 10; set(g.points[i], {cx: v.X(x), cy: v.Y(curve(x)), r: v.side ? 5 : 4}); g.points[i].classList.toggle('open', !on) })
    // The marked points and the neurons that store them.
    const span = reach(k), in_ = h => j => (h === 0 || second) && Math.abs(j / (UNITS - 1) - v.marked[h]) < span, one = in_(0), two = in_(1), shared = g.units.filter((_, j) => one(j) && two(j)).length, own = g.units.filter((_, j) => one(j)).length
    v.marked.forEach((x, h) => { const y = v.Y(curve(x)), show = h === 0 || second; set(g.marks[h], {cx: v.X(x), cy: y, r: v.side ? 10 : 8.5}); g.marks[h].style.opacity = show ? 1 : 0; set(g.cones[h], {d: `M${v.X(x)} ${y}L${v.X(Math.max(0, x - span))} ${v.strip - 6}L${v.X(Math.min(1, x + span))} ${v.strip - 6}Z`}); g.cones[h].style.opacity = show ? '' : 0 })
    g.units.forEach((e, j) => { const n = one(j) + two(j); set(e, {r: v.gap * (n ? .5 : .32), class: `unit u${n}`}) })
    g.caption.innerHTML = (second ? shared ? `<b class="both">${shared} neurons</b> store both marked points.` : '<b>No neuron</b> stores both marked points.' : `<b>${own} of 100 neurons</b> store the marked point.`) + `<span class="hint">${v.side ? 'Point at the curve' : 'Tap'} to mark others.</span>`
    g.subs[0].textContent = 'learned first'; g.subs[1].textContent = second ? 'learned second' : 'not learned yet'
    chart(v, k, both)
    const [a, b] = [D.first[k], D.both[k]], done = r.after - r.before, way = Math.abs(done) < 2 ? u : clamp((right(ys) - r.before) / done, 0, 1)
    return a + (b - a) * way
  },
  mark(v) { v.touch() }
}
const nearest = (xs, x) => xs.reduce((a, b) => Math.abs(b - x) < Math.abs(a - x) ? b : a)
const p = (v, i, y) => v.X(i / GRID).toFixed(1) + ' ' + v.Y(Math.max(-1.6, Math.min(1.6, y))).toFixed(1)
const path = (v, ys, on) => { let d = '', open = false; for (let i = 0; i <= GRID; i++) { const yes = on(i) || i && on(i - 1); if (yes) d += (open && on(i - 1) ? 'L' : 'M') + p(v, i, ys[i]); open = yes } return d || 'M0 0' }
const between = (list, u) => { const a = u * (list.length - 1), i = Math.min(list.length - 2, Math.floor(a)); return list[i].map((y, j) => y + (list[i + 1][j] - y) * (a - i)) }

function chart(v, k, both) {
  const {g, set} = v, rows = v.page.rows, all = rows.every(r => r.open), seen = [new Set(), new Set()], busy = v.busy && v.mode === 'said'
  v.R.forEach((r, q) => { if (rows[q].open && !(busy && q === v.q && rows[q].guess && v.first)) seen[r.both].add(r.k) })
  if (all) for (let i = 0; i < N; i++) { seen[0].add(i); seen[1].add(i) } 
  const data = [D.first, D.both], L = l => l.map((y, i) => (i ? 'L' : 'M') + v.cx(i).toFixed(1) + ' ' + v.cy(y).toFixed(1)).join('')
  data.forEach((l, s) => { set(g.lines[s], {d: all ? L(l) : 'M0 0'}); g.dots[s].forEach((e, i) => { set(e, {cx: v.cx(i), cy: v.cy(l[i]), r: all ? i === k ? 5.5 : 3.5 : 5.5}); e.style.display = seen[s].has(i) ? '' : 'none' }) })
  set(g.lost, {d: all ? L(D.first) + D.both.map((y, i) => [i, y]).reverse().map(([i, y]) => `L${v.cx(i).toFixed(1)} ${v.cy(y).toFixed(1)}`).join('') + 'Z' : 'M0 0'})
  set(g.cur, {x1: v.cx(k), x2: v.cx(k), y1: v.cy(100), y2: v.cy(0) + 6})
  set(g.labels[0], {x: v.C.x + v.C.w, y: v.cy(100) - 14, 'text-anchor': 'end'}); g.labels[0].textContent = k === N - 1 || v.cx(k) + 24 > v.C.x + v.C.w - wide('before', '400 15px FactsSans') ? '' : 'before'
  const end = seen[1].has(11); set(g.labels[1], {x: v.C.x + v.C.w, y: v.cy(D.both[11]) + 27, 'text-anchor': 'end'}); g.labels[1].textContent = end && k !== N - 1 ? 'after' : ''
  // The values at the setting that is drawn on the left.
  const a = D.first[k], b = D.both[k], two = both && seen[1].has(k), apart = Math.abs(a - b) > 12, far = k > 8, x = v.cx(k) + (far ? -11 : 11), anchor = far ? 'end' : 'start', top = y => !far && y > 90 && {x: v.cx(k), y: v.cy(y) - 13, 'text-anchor': 'middle'}
  g.values[0].textContent = seen[0].has(k) && (!two || apart) ? `${k === N - 1 ? 'before ' : ''}${Math.round(a)}%` : ''; set(g.values[0], top(a) || {x, y: v.cy(a) + (a > 90 ? 19 : -8), 'text-anchor': anchor})
  g.values[1].textContent = two ? `${k === N - 1 ? 'after ' : ''}${Math.round(b)}%` : ''; set(g.values[1], top(b) || {x, y: v.cy(b) + (b > 90 ? 19 : far ? 5 : 20), 'text-anchor': anchor})
  const r = rows[v.q], ask = !tried && r.guess && (v.mode === 'wait' || v.guess !== null), gv = v.guess ?? 50
  for (const e of [g.ring, g.says]) e.style.display = ask ? '' : 'none'
  g.knob.style.display = ask && v.mode === 'wait' ? '' : 'none'
  if (ask) { set(g.ring, {cx: v.cx(k), cy: v.cy(gv), r: 8}); set(g.knob, {cx: v.cx(k), cy: v.cy(gv)}); g.says.textContent = v.guess === null ? '?' : v.mode === 'wait' ? gv + '%' : `your guess ${gv}%`; const near = two && Math.abs(gv - b) < 14; set(g.says, {x: v.cx(k) - (near ? -9 : 15), y: v.cy(gv) + (near ? gv > b ? -14 : 28 : 5), 'text-anchor': 'end'}); if (near) g.values[1].setAttribute('y', v.cy(b) + 5)
    // Without room on the left the words stand above the ring.
    const w = wide(g.says.textContent, '700 15px FactsSans'); if (!near && v.cx(k) - 15 - w < v.C.x) set(g.says, {x: Math.max(v.cx(k), v.C.x + w / 2), y: v.cy(gv) - 16, 'text-anchor': 'middle'}) }
  // The handle under the axis: it says which setting is drawn, and later lets you choose one.
  g.grip.classList.toggle('still', !all); g.grip.innerHTML = `${units(k)} neurons`; const mid = clamp(v.cx(k), v.C.x + 24, v.C.x + v.C.w - 34); g.grip.style.left = mid + 'px'; g.grip.style.top = v.cy(0) + 17 + 'px'
  g.grip.tabIndex = all ? 0 : -1; set(g.grip, {'aria-valuenow': units(k), 'aria-valuetext': `${units(k)} neurons: ${Math.round(a)}% right after the first half, ${Math.round(b)}% after both`, 'aria-disabled': !all})
  for (const e of g.back.querySelectorAll('.t')) e.style.display = Math.abs(v.cx(+e.dataset.k) - mid) < (all ? 72 : 56) ? 'none' : ''
}
// Marking other points of the curve, guessing in the chart, and trying the other settings.
function listen(v) {
  const {g} = v, inside = (e, el = v.svg) => { const b = el.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top] }, all = () => v.page.rows.every(r => r.open) && !v.busy
  const mark = e => { const x = (inside(e)[0] - v.X(0)) / (v.X(1) - v.X(0)), h = x < .5 ? 0 : 1, at = nearest(D.points[v.i][h], x); if (v.marked[h] !== at) { v.marked[h] = at; v.touch() } }
  g.over.addEventListener('pointermove', e => { if (e.pointerType !== 'touch') mark(e) }); g.over.addEventListener('click', mark)
  const try_ = k => { k = clamp(k, 0, N - 1); if (tried?.k === k || !tried && v.row.both && v.row.k === k) return; tried = {k, both: 1}; for (const r of v.page.rows) { r.el.classList.remove('on'); r.button.setAttribute('aria-pressed', false) } v.tell(); v.touch() }
  const at = e => try_(Math.round((inside(e)[0] - v.cx(0)) / (v.cx(N - 1) - v.cx(0)) * (N - 1)))
  let held = false
  for (const el of [g.hit, g.grip]) {
    el.style.touchAction = 'pan-y'
    el.addEventListener('pointerdown', e => { if (e.button || !all()) return; held = true; el.setPointerCapture(e.pointerId); g.grip.classList.add('used'); at(e) })
    el.addEventListener('pointermove', e => { if (held) at(e) })
    for (const type of ['pointerup', 'pointercancel']) el.addEventListener(type, () => { held = false })
  }
  g.grip.addEventListener('keydown', e => { const by = {ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, Home: -99, End: 99}[e.key]; if (by && all()) { e.preventDefault(); g.grip.classList.add('used'); try_(now(v.row).k + by) } })
  let mine = false; g.knob.style.touchAction = 'none'; g.knob.style.cursor = 'ns-resize'
  g.knob.addEventListener('pointerdown', e => { if (e.button || !v.page.isNext(v.q)) return; mine = true; g.knob.setPointerCapture(e.pointerId) })
  g.knob.addEventListener('pointermove', e => { if (mine) v.page.hold(v.q, (v.cy(0) - inside(e)[1]) / (v.cy(0) - v.cy(100)) * 100) })
  g.knob.addEventListener('pointerup', () => { if (mine) { mine = false; if (v.guess !== null) v.page.release(v.q) } }); g.knob.addEventListener('pointercancel', () => { mine = false })
}
const row = (k, both) => { const r = {k, both, share: (both ? D.both : D.first)[k]}; r.record = text(r); return r }
const page = Experiment(Free(drawing, [row(11, 0), row(7, 0), row(11, 1), row(7, 1), row(2, 1)]))
