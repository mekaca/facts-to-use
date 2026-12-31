"use strict";
// Experiment 02. D: questions about the topics learned first, with the right answer and what each network said.
// One dot per question. It flies to where its answer lands: right in the middle, or too low or too high by so much.
const EDGE = [.5, 1, 1.5, 2], LAST = EDGE.length, num = x => (x < 0 ? '−' : '') + Math.abs(x).toFixed(1)
const four = i => ({topic: Math.floor(i % 40 / 20) + 1, of: 2}), many = i => ({topic: i % 64 + 1, of: 64})
// The place of an answer: 0 is right, 1 to 4 (or −1 to −4) one more half too high (or too low) each.
const bin = off => Math.sign(off) * EDGE.filter(e => Math.abs(off) > e + 1e-9).length
function row(share, answers, said, about, more) {
  const n = answers.length, off = i => Math.round((said[i] - answers[i]) * 100) / 100, ink = i => !bin(off(i)) ? 0 : more.taken?.[i] === '1' ? 1 : 2
  // Within one place the orange dots lie at the bottom.
  const order = Array.from({length: n}, (_, i) => i).sort((a, b) => (ink(b) === 1) - (ink(a) === 1) || a - b), full = {}, land = []
  for (const i of order) { const b = bin(off(i)); land[i] = [b, full[b] = (full[b] ?? -1) + 1, ink(i)] }
  return {
    share, n, land, full, ask: '', who: i => `question ${i + 1} of ${n}`, name: i => `topic ${about(i).topic}`, ...more,
    tip: (i, hidden) => hidden ? [`topic ${about(i).topic}`, `the answer is ${num(answers[i])}`] : [`says ${num(said[i])}`, `the answer is ${num(answers[i])}`],
    record(i, hidden) {
      const o = off(i), far = Math.abs(o).toFixed(1), k = ink(i)
      return {lines: [['Learned', `topic ${about(i).topic}: the answer is <b>${num(answers[i])}</b>`], ...(hidden ? [['Then', more.then || '64 other topics']] : []), ['Asked again', `it says <b>${hidden ? '?' : num(said[i])}</b>`]],
        verdict: [k, k ? `${o < 0 ? 'Too low' : 'Too high'} by ${far}.${k === 1 ? ' A later topic took its neuron.' : more.why?.(i) || ''}` : far === '0.0' ? 'Right.' : `Close enough, ${far} off.`]}
    }
  }
}

const drawing = {
  dotted: true, ms: 3300, intro: 900,
  build(v) {
    const {make, add} = v, g = v.g = {}
    g.arc = make('path', 'arc'); g.head = make('path', 'head'); const p = make('g', 'plot'); g.zone = make('rect', 'zone', p); g.back = make('g', '', p); p.parentNode.prepend(p)
    g.rel = add('rel lit'); g.names = [0, 1, 2, 3].map(() => add('node')); v.counts = [0, 1, 2].map(() => add('count')); g.per = add('count'); g.mine = add('mine-count'); g.why = add('says'); g.tip = add('tip'); g.tip.hidden = true; v.over = -1
    look(v)
  },
  begin(v) {
    const {row: r} = v, fresh = v.dots.set !== r.set || v.dots.length !== r.n; v.over = -1; v.g.tip.hidden = true
    if (fresh) { v.dots = Array.from({length: r.n}, (_, i) => ({i, x: 0, y: 0, r: 3})); v.dots.set = r.set }
    v.dots.forEach((n, i) => { n.x0 = n.x; n.y0 = n.y; n.r0 = n.r; n.fresh = fresh; n.to = v.mode === 'wait' ? null : r.land[i]; n.wait = v.mode === 'wait' ? (i * 263 % r.n) / r.n * .4 : (i * 263 % r.n) / r.n * .52 })
  },
  place(v) {
    const {g, W, side, set, row: r} = v, H = side ? v.H : v.box.dataset.still ? 512 : 566, low = side ? 50 : 76, at = (e, x, y, how = '') => { e.style.cssText = `left:${x}px;top:${y}px;${how}` }, most = Math.max(...v.R.map(r => r.n))
    const big = side ? clamp(W * .031, 26, 40) : 26, line = big * 1.15, rise = side ? clamp(H * .2, 74, 150) : 0, top = side ? rise + 16 : 0, left = side ? W * .285 : 0, foot = H - low, names = side ? top : v.box.dataset.still ? 74 : 128, roof = names + (side ? line + 30 : 54)
    const s = v.s = (W - left) / 5, mid = left + (W - left) / 2, room = foot - roof - 22; let a = side ? 14 : 8; while (a > 3 && Math.ceil(most / Math.floor(s * .97 / a)) * a > room) a -= .1
    Object.assign(v, {a, foot, mid, rad: a * .41, per: Math.floor(s * .97 / a), half: Math.floor(s * .485 / a), home: {x: 0, y: side ? top + line + 32 : 60, per: Math.floor((side ? left - 34 : W) / a)}, arc: {x1: side ? 40 : 20, x2: mid, h: rise, o: top - 4}})
    const say = [r.name(v.i), 'too low', 'right', 'too high'], size = side ? big : 22, style = `font-size:${size}px;line-height:${size * 1.15}px;white-space:nowrap`
    g.names.forEach((e, k) => { e.textContent = say[k]; const x = k ? mid + (k - 2) * s * 1.62 : 0; at(e, x, k ? names : top, k ? style + ';transform:translateX(-50%)' : `font-size:${big}px;line-height:${line}px;white-space:nowrap`); e.classList.toggle('off', k === 1 || k === 3) })
    v.counts.forEach((e, k) => at(e, mid + (k - 1) * s * 1.62, names + (side ? line + 2 : 27), 'transform:translateX(-50%)')); at(g.per, 0, side ? top + line + 2 : 32)
    v.stepper.style.cssText = side ? `left:0;top:${top + line + 6}px` : 'right:0;top:2px;align-items:flex-end;max-width:none;white-space:nowrap'
    const {x1, x2, h, o} = v.arc; g.arc.parentNode.style.display = ''; for (const e of [g.arc, g.head, g.rel]) e.style.display = side ? '' : 'none'
    set(g.arc, {d: `M${x1} ${o}A${(x2 - x1) / 2} ${h} 0 0 1 ${x2} ${o - 2}`}); set(g.head, {d: 'M-5.500-8 0 1 5.500-8Z', transform: `translate(${x2} ${o + 2})`}); g.rel.innerHTML = `asked again<b>${r.after}</b>`; g.rel.style.cssText += `;left:${(x1 + x2) / 2}px;top:${o - h}px;transform:translate(-50%,${clamp(h * .24, 16, 40)}px)`
    at(g.why, side ? left : 0, side ? roof + 14 : H - 24, side ? `width:${s * 1.9}px` : 'white-space:nowrap')
    set(g.zone, {x: mid - s / 2, width: s, y: roof - 2, height: foot - roof + 2})
    g.back.innerHTML = `<line class="grid" x1="${left}" x2="${W}" y1="${foot}" y2="${foot}"/>` + [-2, -1, 0, 1, 2].map(k => `<line class="grid" x1="${mid + k * s}" x2="${mid + k * s}" y1="${foot}" y2="${foot + 6}"/><text x="${mid + k * s}" y="${foot + 23}" text-anchor="middle">${Math.abs(k)}</text>`).join('') + `<text x="${mid}" y="${foot + 44}" text-anchor="middle">how far off the answer is${side ? '' : ' (right: less than 0.5)'}</text>`
    return H
  },
  draw(v) {
    const {g, c, row: r, t, a, rad, type} = v, waiting = v.mode === 'wait', hue = [[], [], [], []], landed = {}, N = r.n
    let right = 0
    for (const n of v.dots) {
      const dur = type === 'fly' ? .48 : .6, u = type ? clamp((t - n.wait) / dur, 0, 1) : 1, home = [v.home.x + (n.i % v.home.per + .5) * a, v.home.y + (Math.floor(n.i / v.home.per) + .5) * a]; n.b = 1
      if (waiting) { if (n.fresh) { [n.x, n.y] = home; n.b = u } else { const w = ease(u); n.x = n.x0 + (home[0] - n.x0) * w; n.y = n.y0 + (home[1] - n.y0) * w } hue[3].push(n); continue }
      if (n.fresh && !n.x0) { [n.x0, n.y0] = home }
      const [k, j, colour] = n.to, spot = seat(v, k, j)
      if (u >= 1) { [n.x, n.y] = spot; landed[Math.sign(k)] = (landed[Math.sign(k)] || 0) + 1; if (!colour) right++; hue[colour].push(n); continue }
      if (u <= 0) { n.x = n.x0; n.y = n.y0; if (n.fresh) n.b = clamp(t / .1, 0, 1); hue[3].push(n); continue }
      const [x, y, over] = fly(v, n, spot, u); n.x = x; n.y = y; hue[over ? colour : 3].push(n)
    }
    // The guess: as many empty places in the middle.
    const ringN = v.guess === null ? 0 : Math.round(v.guess / 100 * N)
    if (ringN) { c.strokeStyle = ink[0]; c.lineWidth = 1.1; c.globalAlpha = .62; c.beginPath(); for (let j = 0; j < ringN; j++) { const [x, y] = seat(v, 0, j); c.moveTo(x + rad - .5, y); c.arc(x, y, rad - .5, 0, 7) } c.stroke(); c.globalAlpha = 1 }
    hue.forEach((l, i) => { c.fillStyle = ink[i]; c.beginPath(); for (const n of l) { c.moveTo(n.x + rad * n.b, n.y); c.arc(n.x, n.y, rad * n.b, 0, 7) } c.fill() })
    const circle = (n, w) => { c.lineWidth = w; c.strokeStyle = ink[3]; c.beginPath(); c.arc(n.x, n.y, rad + 3.5, 0, 7); c.stroke() }
    if (v.dots[v.i]) circle(v.dots[v.i], 2.25); if (v.over >= 0 && v.over !== v.i) circle(v.dots[v.over], 1.5)
    const tall = Math.ceil(Math.max(ringN, waiting ? 0 : landed[0] || 0) / v.per) * a; g.mine.hidden = v.guess === null
    if (!g.mine.hidden) { g.mine.innerHTML = `your guess: <b>${ringN}</b>`; g.mine.style.cssText = `left:${v.mid}px;top:${v.foot - tall - 24}px;transform:translateX(-50%)` }
    v.counts.forEach((e, k) => { e.innerHTML = waiting ? k === 1 ? v.side ? 'less than 0.5 off: how many?' : 'how many?' : '' : `<b>${landed[k - 1] || 0}</b>` + (k === 1 && v.side ? ' less than 0.5 off' : '') })
    const lost = hue[1].length; g.why.innerHTML = r.taken && !waiting && lost ? `<b class="both">${lost}</b> times a later topic had taken the neuron.` : ''
    g.per.innerHTML = waiting ? 'one dot per question' : ''
    return right / N * 100
  }
}
// The j-th place at k, from the axis up.
function seat(v, k, j) { const per = k ? v.half : v.per, x = k ? v.mid + (Math.sign(k) * (Math.abs(k) + 1) / 2 - Math.sign(k) * .25) * v.s : v.mid; return [x + (j % per - (per - 1) / 2) * v.a, v.foot - 4 - (Math.floor(j / per) + .5) * v.a] }
// Along the arc, off it above the place where the answer lands, and down.
function fly(v, n, [hx, hy], u) {
  if (!v.side) { const w = ease(u); return [n.x0 + (hx - n.x0) * w, n.y0 + (hy - n.y0) * w * w, u > .72] }
  const {x1, x2, h, o} = v.arc, on = t => [x1 + (x2 - x1) * (1 - Math.cos(Math.PI * t)) / 2, o - h * Math.sin(Math.PI * t)]
  if (u < .2) { const w = ease(u / .2), [bx, by] = on(0); return [n.x0 + (bx - n.x0) * w, n.y0 + (by - n.y0) * w, false] }
  const leave = Math.min(.8, Math.acos(clamp(1 - 2 * (hx - x1) / (x2 - x1), -1, 1)) / Math.PI || .8)
  if (u < .7) return [...on((u - .2) / .5 * leave), false]
  const w = (u - .7) / .3, [ax, ay] = on(leave); return [ax + (hx - ax) * (1 - (1 - w) ** 1.7), ay + (hy - ay) * w * w, true]
}
// Looking at single answers.
function look(v) {
  const {canvas, g} = v, find = e => { if (v.busy) return -1; const b = canvas.getBoundingClientRect(), x = e.clientX - b.left - 14, y = e.clientY - b.top - 14; let best = (v.a * 1.3) ** 2, i = -1; for (const n of v.dots) { const d = (n.x - x) ** 2 + (n.y - y) ** 2; if (d < best) { best = d; i = n.i } } return i }
  canvas.addEventListener('pointermove', e => {
    if (e.pointerType === 'touch') return
    const i = find(e); canvas.style.cursor = i < 0 ? 'default' : 'pointer'; if (i === v.over) return
    v.over = i; g.tip.hidden = i < 0
    if (i >= 0) { const [a, b] = v.row.tip(i, v.mode === 'wait'); g.tip.innerHTML = `<b>${a}</b>${b}`; const w = g.tip.offsetWidth / 2; g.tip.style.left = clamp(v.dots[i].x, w, v.W - w) + 'px'; g.tip.style.top = v.dots[i].y + 'px' }
    v.touch()
  })
  canvas.addEventListener('pointerleave', () => { v.over = -1; g.tip.hidden = true; v.touch() }); canvas.addEventListener('click', e => { const i = find(e); if (i >= 0) v.pick(i) })
}
const {right, small, large, mixed, taken, changed} = D.many, first = small.findIndex((s, i) => taken[i] === '1' && Math.abs(s - right[i]) > 1.2 && Math.abs(large[i] - right[i]) < .3)
const page = Experiment(Free(drawing, [
  row(D.share.four, D.four.right, D.four.said, four, {set: 'four', after: 'after 2 later topics', then: '2 other topics'}),
  row(D.share.small, right, small, many, {set: 'many', first, taken, after: 'after 64 later topics'}),
  row(D.share.large, right, large, many, {set: 'many', first, after: 'after 64 later topics', why: i => ` Later topics changed ${changed[i]} of its 100 neurons.`}),
  row(D.share.mixed, right, mixed, many, {set: 'many', first, after: 'all topics mixed', then: 'nothing: all topics came mixed'}),
]))
