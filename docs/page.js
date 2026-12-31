"use strict";
// One experiment, one page. The rows on the left hold the questions and your guesses,
// the stage on the right shows where the answers went. No dependencies.

const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)]
const clamp = (x, a, b) => Math.max(a, Math.min(b, x)), ease = t => t < .5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2
const calm = matchMedia('(prefers-reduced-motion:reduce)'), single = matchMedia('(max-width:959px)')
const INK = ['right', 'stop', 'wrong', 'text']     // 0 right, 1 stopped halfway, 2 wrong, 3 not answered yet
const PREV = '<svg viewBox="0 0 18 18"><path d="M11.500 3 5.500 9l6 6"/></svg>', NEXT = '<svg viewBox="0 0 18 18"><path d="m6.500 3 6 6-6 6"/></svg>'
let ink = []
const readInk = () => { const s = getComputedStyle(document.documentElement); ink = INK.map(k => s.getPropertyValue('--' + k).trim()) }

/* ---------- your guesses ----------
   They are kept in this browser and sent nowhere. A page you have answered opens with its answers,
   and the front page lists them: {"11": {"2": 40}} is a guess of 40 for the third row of experiment 11. */

const Guesses = {
  all() { try { return JSON.parse(localStorage.getItem('facts-to-use')) || {} } catch { return {} } },
  save(all) { try { localStorage.setItem('facts-to-use', JSON.stringify(all)) } catch {} dispatchEvent(new Event('guesses')) },
  put(no, q, v) { const all = this.all(); (all[no] ||= {})[q] = v; this.save(all) },
  clear(no) { const all = this.all(); if (no) delete all[no]; this.save(no ? all : {}) }
}

/* ---------- questions, bars and guesses ---------- */

function Experiment(makeStage) {
  const fig = $('#fig'), titles = $$('.answer b'), no = document.body.dataset.no
  const rows = $$('.ask').map((el, q) => {
    const d = el.dataset, guess = el.classList.contains('guess'), later = el.classList.contains('later')
    return {q, el, guess, later, open: !guess && !later, value: null, percent: d.percent, about: d.note || '', title: d.title, max: +(d.max || 100), unit: d.unit ?? '%',
      button: $('.q', el), bar: $('.bar', el), out: $('output', el), note: $('.note', el), picks: $$('.pick button', el), set: null}
  })
  let cur = rows.find(r => r.guess) || rows[0], waiting = cur.guess, opening = null

  const page = {
    rows, value: q => rows[q].value, isNext: q => isNext(rows[q]),
    count(q, main, second, text) { fill(rows[q], main, second, text) },   // while the first answers come in
    done(q) { if (opening?.q === q) finish(opening) },                    // when they are all there
    hold(q, v) { prepare(rows[q]); rows[q].set(v) }, release(q) { open(rows[q]) }
  }
  const stage = makeStage(page)

  const isNext = r => r.guess && !r.open && !opening && rows.every(x => x.q >= r.q || x.open)
  function fill(r, main, second, text) {
    r.bar?.style.setProperty('--d', main / r.max * 100 + '%'); r.bar?.style.setProperty('--s', second / r.max * 100 + '%')
    if (r.out) r.out.textContent = text
  }
  function finish(r) {
    opening = null
    fill(r, ...stage.share(r.q), r.percent + r.unit)
    if (r.note) r.note.textContent = r.about
    r.bar?.setAttribute('aria-label', `${r.percent}${r.unit}.` + (r.value === null ? '' : ` Your guess was ${r.value}${r.unit}.`))
    r.picks.forEach(b => b.classList.toggle('true', b.dataset.v === r.percent))
    if (r.title) titles.forEach((b, i) => b.classList.toggle('on', i === +r.title))
    // Rows that need no guess open by themselves.
    for (const n of rows.slice(r.q + 1)) {
      if (n.guess) break
      if (n.open) continue
      n.open = true; n.el.classList.add('open'); fill(n, ...stage.share(n.q), n.percent + n.unit); stage.opened?.(n.q)
    }
    mark()
  }
  function mark() {
    for (const r of rows) {
      const next = isNext(r), el = r.el
      el.classList.toggle('on', r === cur); el.classList.toggle('shut', !r.open && !next)
      r.button.setAttribute('aria-pressed', r === cur); r.button.disabled = !r.open && !next
      if (!r.guess || r.open) continue
      if (next && !el.classList.contains('next') && r.note.dataset.then) $('span', r.note).textContent = r.note.dataset.then
      el.classList.toggle('next', next); $('button', r.note).hidden = !next
      if (r.bar) { r.bar.tabIndex = next ? 0 : -1; r.bar.setAttribute('aria-disabled', !next) }
      r.picks.forEach(b => b.disabled = !next)
    }
    stage.mark?.()
  }
  // In one column the drawing moves below the chosen question. The question stays where it is, then glides to the top.
  function bring(r) {
    const before = r.el.getBoundingClientRect().top
    fig.style.order = +r.el.style.order + 1
    if (!single.matches) return false
    const shift = r.el.getBoundingClientRect().top - before
    if (Math.abs(shift) > 1) scrollBy({top: shift, behavior: 'instant'})
    if (before < 90 && fig.getBoundingClientRect().bottom < innerHeight + 40) return false
    r.el.scrollIntoView({block: 'start', behavior: calm.matches ? 'auto' : 'smooth'})
    return true
  }
  function prepare(r) {
    if (cur === r && waiting) return
    if (opening) finish(opening)
    cur = r; waiting = true; stage.wait(r.q); mark()
  }
  function choose(r) {
    bring(r)
    if (opening) finish(opening)
    cur = r; waiting = false; stage.show(r.q, {}); mark()
  }
  // What changes in a row when its answer comes in.
  function unveil(r) {
    r.open = true; r.el.classList.remove('next'); r.el.classList.add('open')
    if (r.el.contains(document.activeElement)) r.button.focus({preventScroll: true})
    if (r.bar) {
      r.bar.removeAttribute('tabindex'); r.bar.setAttribute('role', 'img')
      for (const k of ['aria-valuenow', 'aria-valuetext', 'aria-valuemin', 'aria-valuemax', 'aria-disabled']) r.bar.removeAttribute(k)
      if (r.value !== null) $('.yours', r.el).textContent = `your guess ${r.value}${r.unit}`
    }
    r.picks.forEach(b => b.disabled = true)
    r.note.innerHTML = '&nbsp;'
  }
  function open(r) {
    if (r.open) return
    prepare(r); unveil(r); opening = r; waiting = false; Guesses.put(no, r.q, r.value)
    const slid = bring(r)
    stage.show(r.q, {first: true, delay: slid ? 260 : 0}); mark()
  }

  // On a later visit the rows you have answered are open from the start.
  function recall() {
    const old = Guesses.all()[no] || {}; let last = null
    for (const r of rows) {
      if (!r.guess) continue
      if (!(r.q in old)) break
      const v = old[r.q]; if (r.set) r.set(v); else { r.value = v; r.picks.find(b => +b.dataset.v === v)?.classList.add('mine') }
      unveil(r); stage.opened?.(r.q); finish(r); last = r
    }
    if (!last) return
    cur = last; waiting = false; fig.style.order = +last.el.style.order + 1; stage.show(last.q, {}); mark()
    const kept = $('#kept'); if (!kept) return
    kept.hidden = false; $('button', kept).onclick = () => { Guesses.clear(no); history.scrollRestoration = 'manual'; location.reload() }
  }

  for (const r of rows) {
    r.button.onclick = () => { if (r.open) return choose(r); prepare(r); (r.bar || r.picks[0]).focus({preventScroll: true}) }
    if (!r.guess) continue
    $('button', r.note).onclick = () => { r.set?.(null); open(r) }
    for (const b of r.picks) b.onclick = () => { r.value = +b.dataset.v; b.classList.add('mine'); open(r) }
    if (!r.bar) continue
    const {el, bar, max} = r
    let held = null
    r.set = v => {
      r.value = v === null ? null : Math.round(clamp(v, 0, max)); const at = r.value ?? max / 2
      el.classList.toggle('touched', r.value !== null); bar.style.setProperty('--t', at / max * 100); $('.grip', el).textContent = r.value === null ? 'drag' : at + r.unit
      bar.setAttribute('aria-valuenow', at); bar.setAttribute('aria-valuetext', at + (r.unit === '%' ? ' percent' : r.unit)); stage.guess(r.q, r.value)
    }
    const from = e => { const b = bar.getBoundingClientRect(); r.set((e.clientX - b.left) / b.width * max) }
    bar.setAttribute('aria-valuemin', 0); bar.setAttribute('aria-valuemax', max); r.set(null)
    bar.addEventListener('pointerdown', e => { if (!isNext(r) || e.button) return; bar.setPointerCapture(e.pointerId); held = {was: r.value}; prepare(r); from(e) })
    bar.addEventListener('pointermove', e => { if (held) from(e) })
    bar.addEventListener('pointerup', () => { if (held) { held = null; open(r) } })
    bar.addEventListener('pointercancel', () => { if (held) { r.set(held.was); held = null } })
    bar.addEventListener('keydown', e => {
      if (!isNext(r)) return
      const v = r.value ?? max / 2, to = {ArrowRight: v + 1, ArrowUp: v + 1, ArrowLeft: v - 1, ArrowDown: v - 1, PageUp: v + 10, PageDown: v - 10, Home: 0, End: max}[e.key]
      if (to !== undefined) { e.preventDefault(); prepare(r); r.set(to) }
      else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(r) }
    })
  }

  const fonts = ['300 20px FactsSerif', '400 20px FactsSerif', '700 20px FactsSerif', '400 16px FactsSans', '700 16px FactsSans', 'italic 400 16px FactsSans']
  Promise.all(fonts.map(f => document.fonts.load(f))).catch(() => {}).then(() => {
    readInk(); stage.start(cur.q, waiting); mark(); recall()
    new ResizeObserver(() => stage.resize()).observe($('#stage'))
    matchMedia('(prefers-color-scheme:dark)').addEventListener('change', () => { readInk(); stage.paint() })
    document.documentElement.dataset.ready = 1
  })
  return Object.assign(page, {stage, open: q => open(rows[q]), pick: i => stage.pick?.(i)})
}

/* ---------- text that has to fit ---------- */

const ruler = document.createElement('canvas').getContext('2d')
const wide = (text, font) => { ruler.font = font; return ruler.measureText(text).width }
// Writes a name into its place. Too long: smaller. Far too long: two lines. Returns the width it takes.
function fit(el, text, room, size, line, lead = '') {
  const w1 = (t, b) => wide(t, `400 ${b}px FactsSerif`)
  if (lead) room -= wide(lead + ' ', 'italic 400 16px FactsSans')
  let b = Math.min(size, size * room / w1(text, size)), w = w1(text, b), how = `white-space:nowrap;line-height:${line}px`
  if (b < 21) {
    const parts = text.split(/(?<=[ -])/), half = text.length / 2
    let i = 1, best = 1e9
    for (let k = 1, n = 0; k < parts.length; k++) { n += parts[k - 1].length; if (Math.abs(n - half) < best) { best = Math.abs(n - half); i = k } }
    const top = parts.slice(0, i).join('').trim(), low = parts.slice(i).join('')
    b = Math.min(19, line / 2.04, 19 * room / Math.max(w1(top, 19), w1(low, 19))); w = Math.max(w1(top, b), w1(low, b)); how = `white-space:pre;line-height:${line / 2}px`; text = top + '\n' + low
  }
  el.textContent = text; el.style.cssText = `font-size:${b}px;${how}`
  if (lead) el.insertAdjacentHTML('afterbegin', `<i>${lead} </i>`)
  return w
}

/* ---------- the record above the drawing, and the buttons that step through it ---------- */

// The dots at the end of a sentence, and the number of a layer, stay with the word before them.
const tied = s => String(s).replace(/ …/g, '\u00a0…').replace(/(layers?) (?=\d)/g, '$1\u00a0')
const lines = ({lines, verdict}, hidden) => lines.map(([a, b, how], k) => `<span>${a}</span><p class="quote ${how || ''}">${tied(b)}${k === lines.length - 1 && verdict && !hidden ? `<span class="verdict" style="--ink:var(--${INK[verdict[0]]})">${verdict[1]}</span>` : ''}</p>`).join('')
// Keeps room for the longest record of a page, so the drawing does not move when an answer comes in.
function room(record, texts, more) {
  const e = record.cloneNode(); e.removeAttribute('id'); e.removeAttribute('aria-live'); e.style.cssText = `position:absolute;visibility:hidden;min-height:0;width:${record.clientWidth}px`; record.after(e)
  let h = more ? parseFloat(record.style.minHeight) || 0 : 0; record.style.minHeight = ''; h = Math.max(h, parseFloat(getComputedStyle(record).minHeight) || 0)
  for (const t of texts) { e.innerHTML = t; h = Math.max(h, e.offsetHeight) }
  e.remove(); record.style.minHeight = Math.ceil(h) + 'px'
}
function Stepper(box, go) {
  const e = document.createElement('div'); e.className = 'who'
  e.innerHTML = `<span></span><div class="step"><button type="button" aria-label="Previous">${PREV}</button><button type="button" aria-label="Next">${NEXT}</button></div>`
  const [back, on] = $$('button', e); back.onclick = () => go(-1); on.onclick = () => go(1)
  return box.appendChild(e)
}

/* ---------- the chain ----------
   Names along the top, arcs for what connects them, one dot per answer. Every answer flies along the arcs its
   question needs and lands under what was said. Pages about an ordered scale show lines instead of dots.

   base and each row may give:
     nodes(i)   the names over the columns, for thing i          cols    their shares of the width
     arcs       [{from, to, top, sub, dash, fan}]                path    the arcs this question needs
     land(i)    [column, ink, arcs travelled before falling off] labels  words after the counts
     goal       the column the guess is about                    n, set  how many dots, and of what
     record(i, hidden)  {lines: [[label, html, class]], verdict: [ink, html]}
     tip(i, hidden)     [bold, plain]                            word(i) the answer, to sort equal ones together
     known      the only ones whose words were kept              part(i), parts   piles side by side, one per run
     under      words below a name where no answers land
     anon       only totals were kept, so no single dot can be looked at
     also       arcs that are lit although no answer takes them
     inset      a small drawing beside the arcs: {w, h, build(svg), show(q, waiting, guess, i)}  */

function Chain(base, each) {
  return page => {
    const R = each.map(r => ({ring: 0, main: 0, second: null, first: 0, set: 'people', n: 0, labels: [], lead: [], per: 'one dot per person', ask: 'how many get here?', land: () => [0, 3], ...base, ...r}))
    const box = $('#stage'), record = $('#record'), canvas = document.createElement('canvas'), c = canvas.getContext('2d'), svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
    const add = (name, html = '') => { const e = document.createElement('div'); e.className = name; e.innerHTML = html; return box.appendChild(e) }
    svg.setAttribute('aria-hidden', 'true'); canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', box.dataset.label || '')
    box.append(svg, canvas)
    const most = Math.max(...R.map(r => r.cols.length)), nodes = Array.from({length: most}, () => add('node')), counts = nodes.map(() => add('count'))
    const mine = add('mine-count'), stepper = Stepper(box, by => go(by)), tip = add('tip')
    const runs = Array.from({length: most * Math.max(...R.map(r => r.parts?.length || 1)) || 0}, () => add('part'))
    const plot = base.plot && Plot(box, base.plot, R, page), chosen = {}
    const filled = new Set([0]); for (const r of R) for (let i = 0; i < r.n && !plot; i++) filled.add(r.land(i)[0])
    let q = 0, mode = 'wait', L = null, glide = null, move = null, dots = [], over = -1, frame = 0, built = null, groups = [], rels = [], size = [0, 0]
    tip.hidden = true
    if (plot) canvas.hidden = true
    const inset = base.inset, extra = inset && document.createElementNS('http://www.w3.org/2000/svg', 'svg')
    if (inset) { extra.setAttribute('viewBox', `0 0 ${inset.w} ${inset.h}`); extra.setAttribute('class', 'inset'); extra.setAttribute('aria-hidden', 'true'); box.append(extra); inset.build(extra) }
    const who = () => chosen[R[q].set] ??= R[q].first

    /* where things go */
    const rings = () => { const v = page.value(q); return v === null || plot ? 0 : Math.round(v / page.rows[q].max * R[q].n) }
    const partSizes = r => { const a = new Array(r.parts?.length || 1).fill(0); for (let i = 0; i < r.n; i++) a[r.part?.(i) ?? 0]++; return a }
    function tally(r) { const a = r.cols.map(() => new Array(r.parts?.length || 1).fill(0)); for (let i = 0; i < r.n; i++) a[r.land(i)[0]][r.part?.(i) ?? 0]++; return a }
    const seats = r => { const next = []; return Array.from({length: r.n}, (_, i) => { const p = r.part?.(i) ?? 0; return [next[p] = (next[p] ?? -1) + 1, p] }) }

    function layout() {
      const W = box.clientWidth, side = W >= 640, r = R[q], names = r.nodes(who()), K = names.length, hidden = mode === 'wait', P = r.parts?.length || 1
      const out = {W, H: 0, side, K, a: 0, per: 0, step: 0, col: [], node: [], count: [], arc: [], plot: null}
      const long = r.arcs.map(a => a.to - a.from > 1), both = long.includes(true) && long.includes(false)
      const apart = (j, end) => {     // arcs that meet at one name keep a little distance
        const a = r.arcs[j], k = end ? a.to : a.from
        if (r.arcs.filter(b => b.from === k || b.to === k).length < 2) return 0
        return end ? long[j] ? 9 : -9 : long[j] ? -12 : r.arcs.some((b, m) => b.from === k && long[m]) ? 12 : 9
      }
      if (side) {
        box.style.height = box.style.minHeight = ''
        const H = out.H = box.clientHeight, gap = Math.max(22, W * .026), rise = clamp(H * (plot ? .24 : .29), 92, plot ? 190 : 280), big = clamp(W * .031, 26, 46), line = big * 1.15
        const y0 = rise + 20, y1 = y0 + line + 3, y2 = y1 + 32 + (rise > 210 ? 6 : 0) + (P > 1 ? 24 : 0)
        let x = 0
        r.cols.forEach((share, k) => {
          const w = W * share - gap, used = fit(nodes[k], names[k], w, big, line)
          out.col.push({x, y: y2, w, mid: x + Math.min(w, used) / 2}); out.node.push({x, y: y0}); out.count.push({x, y: y1}); x += W * share
        })
        // The long arc ends to the right of a fan that leads to the same place.
        const past = (a, j) => long[j] && !a.fan ? (Math.max(1, ...r.arcs.map(b => b.to === a.to && b.fan || 1)) - 1) * 5.5 : 0
        out.arc = r.arcs.map((a, j) => ({x1: out.col[a.from].mid + apart(j), x2: out.col[a.to].mid + apart(j, 1) + past(a, j), h: both ? long[j] ? rise - 4 : rise * .56 : rise * .8, o: y0 - 4}))
        if (plot) { out.plot = {x: 0, y: y1 + 20, w: W, h: H - y1 - 20}; return out }
        const w = Math.min(...out.col.filter((_, k) => filled.has(k)).map(k => k.w)), sub = (w - (P - 1) * 16) / P, room = H - y2 - 25, pile = Math.max(...partSizes(r))
        let a = r.n < 100 ? 26 : 18; while (a > 4.5 && Math.ceil(pile / Math.floor(sub / a)) * a > room) a -= .25
        out.a = a; out.per = Math.floor(sub / a); out.step = sub + 16
      } else {
        const left = 46, w = W - left, sub = (w - (P - 1) * 10) / P, line = 32, sizes = partSizes(r), mid = []
        // Beside the questions the dots get smaller until the drawing ends inside the window.
        const floor = single.matches || plot ? 1e9 : innerHeight - box.getBoundingClientRect().top - scrollY - 12
        names.forEach((name, k) => fit(nodes[k], name, k > (plot ? 1 : 0) ? w : w - 118, 27, line, r.lead[k]))
        for (let a = clamp(w / (r.n > 600 ? 38 : r.n < 100 ? 20 : 30), 6.5, r.n < 100 ? 18 : 11); ; a -= .5) {
          const per = Math.floor(sub / a), piles = plot ? null : hidden ? r.cols.map((_, k) => k ? [0] : sizes) : tally(r), lines = k => plot ? 0 : Math.max(...piles[k].map(n => Math.ceil(n / per)))
          Object.assign(out, {a, per, step: sub + 10, node: [], count: [], col: []}); mid.length = 0
          let y = inset ? inset.h + 26 : 2
          for (let k = 0; k < K; k++) {
            const counted = !plot && (hidden ? k === 0 || k === r.goal : k), top = y + line + (counted ? P > 1 ? 48 : 26 : 6), ringed = k === r.goal && !plot && (hidden || rings())
            const deep = k !== r.goal ? lines(k) : Math.max(lines(k), hidden && !plot ? Math.ceil(Math.max(...sizes) / per) : Math.ceil(rings() / P / per))
            out.node.push({x: left, y}); out.count.push({x: left, y: y + line - 1}); out.col.push({x: left, y: top, w}); mid.push(y + 17)
            y = !k && !hidden && !plot ? y + 64 : top + deep * a + (ringed ? 22 : 0) + (plot ? 8 : 14)
            if (k === (hidden || plot ? r.goal : K - 1)) out.H = y - 8
          }
          if (out.H <= floor || a <= 5) break
        }
        out.arc = r.arcs.map((a, j) => ({x1: mid[a.from] + Math.round(apart(j) * .44), x2: mid[a.to] + Math.round(apart(j, 1) * .44), h: long[j] ? 39 : 22, o: left - 6}))
        if (plot) { out.plot = {x: 0, y: out.H + 14, w: W, h: 290}; out.H += 304 }
      }
      return out
    }
    const blend = (a, b, v) => typeof b === 'number' ? typeof a === 'number' ? a + (b - a) * v : b : Array.isArray(b) ? b.map((x, i) => blend(a?.[i], x, v)) : b && typeof b === 'object' ? Object.fromEntries(Object.keys(b).map(k => [k, blend(a?.[k], b[k], v)])) : b
    const onArc = (k, t) => { const {x1, x2, h, o} = L.arc[k], b = x1 + (x2 - x1) * (1 - Math.cos(Math.PI * t)) / 2, d = o - h * Math.sin(Math.PI * t); return L.side ? [b, d] : [d, b] }
    const offArc = (k, v) => { const {x1, x2} = L.arc[k]; return Math.acos(clamp(1 - 2 * (v - x1) / (x2 - x1), -1, 1)) / Math.PI }
    const slot = (k, j, p = 0) => { const s = L.col[k]; return [s.x + p * L.step + (j % L.per + .5) * L.a, s.y + (Math.floor(j / L.per) + .5) * L.a] }

    function build() {
      const arcs = R[q].arcs
      if (arcs === built) return
      built = arcs; rels.forEach(e => e.remove())
      svg.innerHTML = arcs.map(a => `<g class="${a.dash ? 'dash' : ''}"><path class="arc"/><path class="head" d="M-5.500-8 0 1 5.500-8Z"/></g>`).join('')
      groups = $$('g', svg); rels = arcs.map(a => add('rel', `${a.top}<b>${a.sub || '&nbsp;'}</b>`))
    }
    function apply(l) {
      const put = (e, {x, y}) => { e.style.left = x + 'px'; e.style.top = y + 'px' }, r = R[q]
      nodes.forEach((e, k) => { e.hidden = counts[k].hidden = k >= l.K; if (k >= l.K) return; put(e, l.node[k]); put(counts[k], l.count[k]); e.classList.toggle('off', k > r.goal); e.classList.toggle('hid', mode === 'wait' && k > r.goal && !(l.side && r.arcs.some(a => a.to === k))) })
      stepper.style.cssText = !l.side ? `right:0;top:${l.node[0].y - 2}px;align-items:flex-end` : plot ? `right:0;top:${l.node[0].y - 2}px;align-items:flex-end` : `left:0;top:${l.count[0].y}px;max-width:${l.col[0].w + 12}px`
      box.style.minHeight = l.side ? '' : '0'; if (!l.side) box.style.height = l.H + 'px'
      stepper.hidden = !!r.anon && mode === 'said'
      l.arc.forEach(({x1, x2, h, o}, i) => {
        const [line, head] = groups[i].children, half = (x2 - x1) / 2
        // A fan ends at several places next to each other, one for each thing it leads to.
        const F = r.arcs[i].fan || 1, ends = Array.from({length: F}, (_, k) => x2 + (k - (F - 1) / 2) * (l.side ? 11 : 0))
        line.setAttribute('d', ends.map(e => l.side ? `M${x1} ${o}A${(e - x1) / 2} ${h} 0 0 1 ${e} ${o - 2}` : `M${o} ${x1}A${h} ${half} 0 0 0 ${o - 1} ${e}`).join(''))
        head.setAttribute('d', ends.map(e => `M${(l.side ? e - x2 : 0) - 5.5}-8l5.500 9 5.500-9Z`).join(''))
        head.setAttribute('transform', l.side ? `translate(${x2} ${o + 2})` : `translate(${o + 3} ${x2}) rotate(-90)`)
        groups[i].style.display = !l.side && mode === 'wait' && Math.max(r.arcs[i].from, r.arcs[i].to) > r.goal ? 'none' : ''
        rels[i].hidden = !l.side; if (l.side) { put(rels[i], {x: (x1 + x2) / 2, y: o - h}); inside(i, l) }
      })
      if (plot) plot.place(l.plot, l.side)
      if (inset) { const k = l.side ? Math.min(1.3, l.col[l.K - 1].w / inset.w, (l.node[0].y - 14) / inset.h) : 1; extra.style.cssText = `width:${inset.w * k}px;height:${inset.h * k}px;left:${l.side ? l.col[l.K - 1].x : 46}px;top:${l.side ? Math.max(0, l.node[0].y - 14 - inset.h * k) / 2 : 0}px` }
    }
    // The words of an arc stand a little below its top. If a line would come too close, they go where every line is
    // farthest, and only when that is not enough do they get smaller.
    function inside(i, l) {
      const e = rels[i], me = l.arc[i], x = (me.x1 + me.x2) / 2, top = me.o - me.h, line = []
      e.style.fontSize = ''; const full = parseFloat(getComputedStyle(e).fontSize)
      l.arc.forEach((a, k) => { const F = R[q].arcs[k].fan || 1; for (const end of F > 1 ? [a.x2 - (F - 1) * 5.5, a.x2 + (F - 1) * 5.5] : [a.x2]) for (let j = 0; j <= 48; j++) line.push([(a.x1 + end) / 2 - Math.cos(Math.PI * j / 48) * (end - a.x1) / 2 - x, a.o - Math.sin(Math.PI * j / 48) * a.h - top]) })
      let best = {free: -1}
      for (const share of [1, .92, .85]) {
        const size = full * share, words = [[wide(e.firstChild.data, `italic 400 ${size}px FactsSans`) / 2, 0], [wide(e.lastChild.textContent, `700 ${size}px FactsSans`) / 2, 1]]
        const free = off => Math.min(...words.flatMap(([w, k]) => { const a = off + size * (.24 + 1.25 * k), b = a + size * .74; return line.map(([X, Y]) => Math.hypot(Math.max(0, Math.abs(X) - w), Math.max(0, a - Y, Y - b))) }))
        const last = Math.max(16, me.h - size * 2.5 - 4), all = []
        for (let off = 4; off <= last; off++) all.push({size, off, free: free(off)})
        const good = all.find(o => o.off >= 16 && o.free >= 8), most = all.reduce((a, b) => b.free > a.free ? b : a)
        if (good || most.free > best.free + (best.free < 4.5 ? 0 : 99)) best = good || most
        if (best.free >= 4.5) break
      }
      e.style.fontSize = best.size + 'px'; e.style.transform = `translate(-50%,${best.off}px)`
    }
    function sheet(H) {
      const o = devicePixelRatio || 1, w = Math.round((box.clientWidth + 28) * o), h = Math.round((H + 28) * o)
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; canvas.style.width = w / o + 'px'; canvas.style.height = h / o + 'px' }
      c.setTransform(o, 0, 0, o, 14 * o, 14 * o)
    }
    // Goes to the new layout, at once or gliding. Only the tall layout glides: there the names move.
    function settle(ms = 0, straight = false, delay = 0) {
      build(); const to = layout(); box.classList.toggle('waiting', mode === 'wait')
      if (ms && L && !to.side && L.side === to.side && L.W === to.W && L.K === to.K && L.arc.length === to.arc.length) { glide = {a: L, b: to, start: performance.now() + delay, ms, straight}; sheet(Math.max(L.H, to.H)); apply(L) }
      else { glide = null; L = to; sheet(to.H); apply(to) }
    }

    /* the dots */
    function targets(r) {
      const piles = new Map(), often = new Map()
      for (let i = 0; i < r.n; i++) {
        const [k, colour, hops] = r.land(i), p = r.part?.(i) ?? 0, w = r.word?.(i) ?? ''
        often.set(w, (often.get(w) || 0) + 1)
        const key = k * 16 + p; if (!piles.has(key)) piles.set(key, []); piles.get(key).push({i, k, r: colour, hops, p, w})
      }
      const to = new Array(r.n)
      for (const g of piles.values()) {
        if (g[0].k > r.goal) g.sort((a, b) => a.r - b.r || often.get(b.w) - often.get(a.w) || a.w.localeCompare(b.w) || a.i - b.i)
        g.forEach(({i, k, r: colour, hops, p}, j) => to[i] = {k, r: colour, hops, p, j})
      }
      return to
    }
    function spot(n, u) {
      // u runs from 0 to 1: gather at the first arc, follow the arcs, leave the last one above the answer and drop onto the pile.
      const path = R[q].path, [hx, hy] = slot(n.k, n.j, n.p), end = built[path[path.length - 1]].to, falls = n.k > end, legs = n.hops || path.length, last = path[legs - 1]
      if (u < .2) { const t = ease(u / .2), [bx, by] = onArc(path[0], 0); return [n.x0 + (bx - n.x0) * t, n.y0 + (by - n.y0) * t, 0] }
      const cut = .74, leave = falls ? .7 : Math.min(1, offArc(last, L.side ? hx : hy))
      if (u < cut) { const t = (u - .2) / (cut - .2) * legs, i = Math.min(legs - 1, Math.floor(t)); return [...onArc(path[i], (t - i) * (i === legs - 1 ? leave : 1)), 0] }
      const t = (u - cut) / (1 - cut), [ax, ay] = onArc(last, leave), dx = hx - ax, dy = hy - ay
      if (!L.side) return [ax + dx * (1 - (1 - t) ** 2), ay + dy * t, 1]
      return falls ? [ax + dx * (1 - (1 - t) ** 1.6), ay + dy * t ** 2.2, 1] : [ax + dx * t, ay + dy * t * t, 1]
    }
    function paint(now = performance.now()) {
      if (glide) {
        const v = clamp((now - glide.start) / glide.ms, 0, 1)
        L = v < 1 ? blend(glide.a, glide.b, glide.straight ? v : ease(v)) : glide.b; if (v < 1) L.per = glide.b.per; apply(L)
        if (v >= 1) { glide = null; sheet(L.H) }
      }
      if (plot) return plot.paint(q, mode, move, now)
      const r = R[q], rad = L.a * .4, ringN = rings(), hue = [[], [], [], []], landed = r.cols.map(() => 0), each = {}, inks = [0, 0, 0, 0]
      c.clearRect(-14, -14, L.W + 28, canvas.height)
      let flying = 0
      for (const n of dots) {
        const u = move ? (now - move.start - n.wait) / n.ms : 1
        n.b = 1
        if (u >= 1) { [n.x, n.y] = slot(n.k, n.j, n.p); landed[n.k]++; each[[n.k, n.p]] = (each[[n.k, n.p]] || 0) + 1; inks[n.r]++; hue[n.r].push(n); continue }
        flying++
        if (move.type === 'grow') { [n.x, n.y] = slot(n.k, n.j, n.p); n.b = clamp(u, 0, 1); hue[3].push(n); continue }
        if (u <= 0) { if (n.fresh) [n.x0, n.y0] = slot(0, n.j0, n.p); n.x = n.x0; n.y = n.y0; n.b = n.fresh ? clamp((now - move.start) / 260, 0, 1) : 1; hue[move.type === 'back' ? n.r0 : 3].push(n); continue }
        if (move.type === 'back') { const [hx, hy] = slot(n.k, n.j, n.p), t = ease(u); n.x = n.x0 + (hx - n.x0) * t; n.y = n.y0 + (hy - n.y0) * t; hue[3].push(n); continue }
        const [x, y, coloured] = spot(n, u); n.x = x; n.y = y; hue[coloured ? n.r : 3].push(n)
      }
      // The guess: as many empty places under the name it is about.
      const P = r.parts?.length || 1
      if (ringN) {
        c.strokeStyle = ink[r.ring]; c.lineWidth = 1.1; c.globalAlpha = .62; c.beginPath()
        for (let j = 0; j < ringN; j++) { const [x, y] = slot(r.goal, Math.floor(j / P), j % P); c.moveTo(x + rad - .5, y); c.arc(x, y, rad - .5, 0, 7) }
        c.stroke(); c.globalAlpha = 1
      }
      mine.hidden = page.value(q) === null
      if (!mine.hidden) { mine.innerHTML = `your guess: <b>${ringN}</b>`; mine.style.left = L.col[r.goal].x + 'px'; mine.style.top = L.col[r.goal].y + Math.max(Math.ceil(ringN / P / L.per), mode === 'wait' ? 0 : Math.max(...Array.from({length: P}, (_, p) => Math.ceil((each[[r.goal, p]] || 0) / L.per)))) * L.a + 3 + 'px' }
      hue.forEach((l, i) => { c.fillStyle = ink[i]; c.beginPath(); for (const n of l) if (n.b > 0) { c.moveTo(n.x + rad * n.b, n.y); c.arc(n.x, n.y, rad * n.b, 0, 7) } c.fill() })
      const circle = (n, w) => { c.lineWidth = w; c.strokeStyle = ink[3]; c.beginPath(); c.arc(n.x, n.y, rad + 3.5, 0, 7); c.stroke() }, i = who()
      if (dots[i]?.b === 1 && !(r.anon && mode === 'said')) circle(dots[i], 2.25)
      if (r.known && mode === 'said' && !flying && !box.dataset.still) for (const k of r.known) if (k !== i) circle(dots[k], 1)
      if (over >= 0 && over !== i) circle(dots[over], 1.5)
      counts.forEach((e, k) => {
        if (mode === 'wait') e.textContent = !k ? r.per : k === r.goal ? r.ask : ''
        else e.innerHTML = k && r.labels[k] ? landed[k] || !flying ? `<b>${landed[k]}</b> ${r.labels[k]}` : '' : r.under?.[k] || ''
      })
      runs.forEach((e, j) => {
        const k = Math.floor(j / P), p = j % P, some = P > 1 && k < L.K && (mode === 'wait' ? !k : each[[k, p]])
        e.hidden = !some; if (some) { e.innerHTML = k && L.step < 66 ? `<b>${some}</b>` : r.parts[p] + (k ? ` <b>${some}</b>` : ''); e.style.left = L.col[k].x + p * L.step + 'px'; e.style.top = L.col[k].y - 23 + 'px' }
      })
      if (move?.first) { const {max, unit} = page.rows[q], part = k => inks[k] / r.n * max; page.count(q, part(r.main), r.second === null ? 0 : part(r.second), Math.round(part(r.main)) + unit) }
      return flying
    }
    function loop(t) {
      frame = 0
      if (paint(t) || glide) frame = requestAnimationFrame(loop)
      else if (move) { const m = move; move = null; ended(m); paint(t) }
    }
    const touch = () => { if (!frame && L) paint() }
    function play(type, how = {}) {
      box.classList.toggle('flying', type === 'fly')
      if (calm.matches) { if (frame) cancelAnimationFrame(frame); frame = 0; glide = null; move = null; settle(); plot?.end(q, mode); ended({type, q, ...how}); paint(); return }
      move = {type, q, start: performance.now() + (how.delay || 0), ...how}
      if (!frame) frame = requestAnimationFrame(loop)
    }
    function ended(m) { box.classList.remove('flying'); if (m.first) { page.done(m.q); tell() } mark() }
    // Another question may be about other things: then its dots appear where they start.
    function stock(r) {
      const fresh = dots.set !== r.set || dots.length !== r.n
      if (fresh) { dots = seats(r).map(([j, p], i) => ({i, j, j0: j, p, k: 0, r: 3, r0: 3, x: 0, y: 0, x0: 0, y0: 0, b: 0})); dots.set = r.set }
      dots.forEach(n => { n.fresh = fresh; n.x0 = n.x; n.y0 = n.y; n.r0 = n.r })
      return fresh
    }

    /* waiting for a guess, and showing what came out */
    function wait(to) {
      q = to; mode = 'wait'; tip.hidden = true; over = -1
      const r = R[q], fresh = stock(r), at = seats(r), N = r.n
      dots.forEach((n, i) => Object.assign(n, {k: 0, r: 3, j: at[i][0], p: at[i][1], wait: (i * 263 % N) / N * 220, ms: 480}))
      settle(520); tell(); play(fresh ? 'grow' : 'back')
    }
    function show(to, how = {}) {
      const r = R[to], fresh = stock(r), pile = mode === 'wait' || fresh, N = r.n, at = targets(r)
      q = to; mode = 'said'; tip.hidden = true; over = -1
      if (r.known && !r.known.includes(who())) chosen[r.set] = r.known[0]
      const per = !fresh && L ? L.per : (build(), layout().per), deep = Math.ceil(Math.max(1, ...partSizes(r)) / per)
      // The pile empties from the bottom; in the tall layout the names close up behind it.
      dots.forEach((n, i) => Object.assign(n, at[i], {wait: pile ? (1 - (Math.floor(n.j0 / per) + .5) / deep) * 1050 + (i * 263 % 97) * 1.6 + (fresh ? 260 : 0) : (i * 263 % N) / N * 1100, ms: 1500 + (i * 97 % 50) * 5 + (r.path.length - 1) * 700}))
      settle(pile ? 1080 : 600, pile, pile ? 230 + (how.delay || 0) : 0); tell(how.first); play('fly', how)
    }
    function mark() {
      groups.forEach((g, i) => { const on = R[q].path.includes(i) || !!R[q].also?.includes(i); g.classList.toggle('lit', on); rels[i].classList.toggle('lit', on) })
      inset?.show(q, mode === 'wait', page.value(q), who())
    }

    /* the record of one of them */
    const text = (r, i, hidden, at = null) => lines(r.record(i, hidden, at), hidden)
    const reserve = more => room(record, R.map(r => { const i = chosen[r.set] ?? r.first; return text(r, r.known && !r.known.includes(i) ? r.known[0] : i, false) }), more)
    function tell(hide) {
      const r = R[q], i = who()
      record.innerHTML = text(r, i, mode === 'wait' || !!hide, plot?.at)
      stepper.firstChild.textContent = r.who ? r.who(i) : r.known ? `${r.known.indexOf(i) + 1} of ${r.known.length} whose words we kept` : `person ${i + 1} of ${r.people || r.n}`
    }
    function pick(i) { chosen[R[q].set] = i; if (move) return; reserve(true); settle(); tell(); mark(); paint(0) }
    function go(by) {
      const r = R[q], l = mode === 'said' && r.known, n = r.people || r.n
      pick(l ? l[(l.indexOf(who()) + by + l.length) % l.length] : (who() + by + n) % n)
    }

    /* looking at single dots */
    const find = e => {
      if (move || !R[q].tip || R[q].anon && mode === 'said') return -1
      const b = canvas.getBoundingClientRect(), x = e.clientX - b.left - 14, y = e.clientY - b.top - 14, r = R[q]
      let best = (L.a * 1.3) ** 2, i = -1
      for (const n of dots) { const d = (n.x - x) ** 2 + (n.y - y) ** 2; if (d < best && (!r.known || mode === 'wait' || r.known.includes(n.i))) { best = d; i = n.i } }
      return i
    }
    canvas.addEventListener('pointermove', e => {
      if (e.pointerType === 'touch') return
      const i = find(e), words = i < 0 ? null : R[q].tip(i, mode === 'wait'); canvas.style.cursor = i < 0 ? 'default' : 'pointer'
      if (i === over) return
      over = i; tip.hidden = !words
      if (words) { tip.innerHTML = `<b>${words[0]}</b>${words[1] || ''}`; const half = tip.offsetWidth / 2; tip.style.left = clamp(dots[i].x, half, Math.max(half, L.W - half)) + 'px'; tip.style.top = dots[i].y + 'px' }
      touch()
    })
    canvas.addEventListener('pointerleave', () => { over = -1; tip.hidden = true; touch() })
    canvas.addEventListener('click', e => { const i = find(e); if (i >= 0) { tip.hidden = true; pick(i) } })
    if (plot) plot.moved = () => tell(mode === 'said' && !!move?.first)

    return {
      wait, show, mark, pick, paint: touch,
      guess: () => { if (inset && L) mark(); touch() },
      opened: to => { plot?.reveal(to); touch() },
      share: to => { const r = R[to]; if (plot) return [plot.value(to), 0]; const a = [0, 0, 0, 0]; for (let i = 0; i < r.n; i++) a[r.land(i)[1]]++; const full = page.rows[to].max / r.n; return [a[r.main] * full, r.second === null ? 0 : a[r.second] * full] },
      start(to, waiting) {
        q = to; mode = waiting ? 'wait' : 'said'; const r = R[q]
        reserve(); stock(r); if (!waiting) targets(r).forEach((t, i) => Object.assign(dots[i], t))
        settle(); mark(); tell(); size = [box.clientWidth, box.clientHeight]
        dots.forEach((n, i) => Object.assign(n, {wait: 150 + i / r.n * 765, ms: 160})); play('grow')
      },
      resize() {
        const w = box.clientWidth, h = box.clientHeight
        if (!L || !w || w === size[0] && (h === size[1] || !L.side)) return
        if (w !== size[0]) reserve(); size = [w, box.clientHeight]; settle(); if (!move) paint(0)
      },
      get state() { return {q, mode, L, dots, busy: !!(move || frame || glide), counts: counts.map(e => e.textContent), who: who(), plot} }
    }
  }
}

/* ---------- the invented world of experiments 03 to 06 ----------
   Its people, cities and countries have only numbers, and only totals were kept: how many of n were right. */

const three = (first, second, third = 'never told') => [{from: 0, to: 1, top: 'lives in', sub: first}, {from: 1, to: 2, top: 'is in', sub: second}, {from: 0, to: 2, top: 'lives in the country', sub: third, dash: true}]
function Total({n, right, example: [person, city, country], goal = 2, hidden, said, note, ...more}) {
  const thing = goal === 1 ? 'city' : 'country'
  return {n, goal, anon: true, tip: null, path: goal === 1 ? [0] : [2], labels: ['', goal === 1 ? 'right' : '', goal === 2 ? 'right' : '', 'wrong'], land: i => i * 187 % n < right ? [goal, 0] : [3, 2], who: () => '',
    nodes: () => [`person ${person}`, `city ${city}`, `country ${country}`, `another ${thing}`],
    record: (i, waiting) => waiting ? {lines: hidden} : {lines: said, verdict: [3, note]}, ...more}
}

/* ---------- the network of experiments 03 and 05, beside the arcs ----------
   Four layers from left to right, and a memory below them. show gets what a question is about:
   {top, low, layers: [the ones that change], cells: the share of the memory that changes, reads: [layers that read it]} */

function Net(about) {
  const NS = 'http://www.w3.org/2000/svg', at = k => 8 + k * 46, CELLS = 48, p = {}
  return {
    w: 206, h: 152,
    build(svg) {
      const make = (tag, name, o = {}, text = '') => { const e = document.createElementNS(NS, tag); e.setAttribute('class', name); for (const k in o) e.setAttribute(k, o[k]); e.textContent = text; return svg.appendChild(e) }
      p.top = make('text', 'strong', {x: 0, y: 13}); make('path', 'wire', {d: `M0 51H${at(3) + 26}`})
      p.reads = [0, 1, 2, 3].map(k => make('path', 'wire', {d: `M${at(k) + 8} 80V104`}))
      p.layers = [0, 1, 2, 3].map(k => make('rect', 'part', {x: at(k), y: 24, width: 16, height: 54}))
      p.cells = Array.from({length: CELLS}, (_, i) => make('rect', 'cell', {x: 1 + i % 24 * 7, y: 105 + Math.floor(i / 24) * 7, width: 5.5, height: 5.5})); p.low = make('text', '', {x: 0, y: 140})
    },
    show(q, waiting, guess) {
      const s = about(q, waiting, guess), some = Math.round((s.cells || 0) * CELLS); p.top.textContent = s.top; p.low.textContent = s.low
      p.layers.forEach((e, k) => e.classList.toggle('dark', !!s.layers?.includes(k + 1))); p.reads.forEach((e, k) => { e.style.display = s.reads.includes(k + 1) ? '' : 'none'; e.classList.toggle('dark', !!s.strong) })
      p.cells.forEach((e, i) => e.classList.toggle('dark', (i * 19 + 5) % CELLS < some))
    }
  }
}

/* ---------- lines over an ordered scale ----------
   spec: {x: [names], brief: {place: name on a phone}, axis, max, step, unit, series: [{name, v, ink, runs}], refs: [{v, name}], gap}
   runs are the single runs behind a mean, drawn thin. The places from gap on stand apart, without a line to them.
   A row says which line it is about (line), where the guess is made (at), and how far the line may then be drawn (upto). */

function Plot(box, spec, R, page) {
  const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg'), N = spec.x.length, max = spec.max || 100, unit = spec.unit ?? '%'
  svg.classList.add('plot'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', box.dataset.label || ''); box.append(svg)
  const make = (tag, name, to = svg) => { const e = document.createElementNS(NS, tag); if (name) e.setAttribute('class', name); return to.appendChild(e) }, set = (e, o) => { for (const k in o) e.setAttribute(k, o[k]) }
  const drawn = spec.series.map((_, s) => Math.max(-1, ...R.map((r, q) => r.line === s && page.rows[q].open ? r.upto : -1)))
  let B = null, X, Y, at = null, last = {q: 0, mode: 'wait'}, spread = true, fixed = []
  const back = make('g'), refs = make('g'), back2 = make('g'), hair = make('line', 'cur'), to = make('path', 'to'), front = make('g'), ring = make('circle', 'mine'), says = make('text', 'val'), hit = make('rect', 'hit'), knob = make('circle', 'hit')
  const many = spec.series.length > 1, S = spec.series.map(s => ({s, key: make('path', `ser c${s.ink}`), line: make('path', `ser c${s.ink}`, front), thin: (s.runs || []).map(() => make('path', `ser thin c${s.ink}`, back2)), few: (s.runs || []).map(() => make('circle', `pt c${s.ink}`, back2)), pts: s.v.map(() => make('circle', `pt c${s.ink}`, front)), name: make('text', 'name'), vals: s.v.map(() => make('text', 'val'))}))
  set(hit, {fill: 'transparent'}); set(knob, {fill: 'transparent', r: 26})
  svg.append(hit, knob)
  const value = q => { const r = R[q]; return r.line === undefined ? r.level : spec.series[r.line].v[r.at] }
  const fmt = v => (Math.abs(v) < 10 && v % 1 && spec.fine ? v.toFixed(1) : Math.round(v)) + unit

  function place(b, side) {
    B = b; const right = side ? Math.max(...spec.series.map(s => wide(s.name, '700 15px FactsSans')), 0) + (many ? 44 : 22) : 14, left = 44, top = 24, low = 46
    X = i => b.x + left + 10 + (b.w - left - right - 20) * (N > 1 ? i / (N - 1) : .5); Y = v => b.y + top + (b.h - top - low) * (1 - v / max)
    back.innerHTML = ''; refs.innerHTML = ''; fixed = []
    for (let v = 0; v <= max; v += spec.step || 50) { set(make('line', 'grid', back), {x1: b.x + left, x2: b.x + b.w - right, y1: Y(v), y2: Y(v)}); const t = make('text', '', back); set(t, {x: b.x + left - 10, y: Y(v) + 5, 'text-anchor': 'end'}); t.textContent = v + unit }
    const small = (X(1) - X(0)) < 30
    spec.x.forEach((n, i) => { if (small && i % 2) return; const t = make('text', '', back); set(t, {x: X(i), y: Y(0) + 21, 'text-anchor': 'middle'}); t.textContent = !side && spec.brief?.[i] || n })
    const t = make('text', '', back); set(t, {x: b.x + left, y: Y(0) + 42}); t.textContent = spec.axis
    for (const f of spec.refs || []) { set(make('line', 'ref', refs), {x1: b.x + left, x2: b.x + b.w - right, y1: Y(f.v), y2: Y(f.v)}); const t = make('text', 'name', refs); set(t, {x: side && f.end ? b.x + b.w - right + 12 : b.x + left + 6, y: Y(f.v) + (side && f.end ? 5 : f.below ? 18 : -8)}); t.textContent = f.name; const g = t.getBBox(); fixed.push({l: g.x - 4, r: g.x + g.width + 4, t: g.y + 3, b: g.y + g.height - 2}) }
    set(hit, {x: b.x + left - 12, y: b.y, width: b.w - left - right + 24, height: b.h - 20})
    spread = side; draw(last.q, last.mode)
  }
  // Puts a label on the first of the given spots where nothing else stands, or on the one with the least trouble.
  function seat(e, spots, taken, key) {
    const {width, height: h} = e.getBBox(), w = width + (key ? 22 : 0); let best = null
    for (const [x, y, anchor] of spots) {
      const l = anchor === 'end' ? x - w : anchor === 'middle' ? x - w / 2 : x, b = {l: l - 3, r: l + w + 3, t: y - h * .76, b: y + h * .2}
      let bad = Math.max(0, B.x - b.l) * 60 + Math.max(0, b.r - B.x - B.w - 3) * 60 + Math.max(0, B.y - b.t) * 60 + (b.l < X(N - 1) + 10 ? Math.max(0, b.b - Y(0) - 1) * 60 : 0)
      for (const o of taken) bad += (o.soft ? 1 : 12) * Math.max(0, Math.min(b.r, o.r) - Math.max(b.l, o.l)) * Math.max(0, Math.min(b.b, o.b) - Math.max(b.t, o.t))
      if (!best || bad < best.bad) best = {bad, b, x, y, anchor}
      if (bad < 1) break
    }
    if (best) { set(e, {x: best.x + (key && best.anchor === 'start' ? 22 : 0), y: best.y, 'text-anchor': best.anchor}); taken.push(best.b); if (key) set(key, {d: `M${best.b.l + 3} ${best.y - 5}h15`, 'stroke-width': 4}) }
  }
  function draw(q, mode) {
    last = {q, mode}; const r = R[q], guess = page.value(q), waiting = mode === 'wait', busy = moving
    S.forEach(({s, line, pts, name, vals}, k) => {
      const p = drawn[k], strong = r.line === k
      const way = v => {
        let d = ''; for (let i = 0; i <= Math.min(N - 1, Math.floor(p)); i++) d += (i && i !== spec.gap ? 'L' : 'M') + X(i) + ' ' + Y(v[i])
        if (p > 0 && p % 1 && Math.floor(p) + 1 !== spec.gap) { const i = Math.floor(p); d += `L${X(p)} ${Y(v[i] + (v[i + 1] - v[i]) * (p - i))}` }
        return d
      }
      const d = way(s.v)
      S[k].thin.forEach((e, j) => { set(e, {d: way(s.runs[j]) || 'M0 0', opacity: p < 0 ? 0 : 1}); set(S[k].few[j], spec.gap !== undefined && p >= spec.gap ? {cx: X(spec.gap), cy: Y(s.runs[j][spec.gap]), r: 3.5, opacity: 1} : {opacity: 0}) })
      set(line, {d: d || 'M0 0', 'stroke-width': strong ? 3.25 : 2.25, opacity: p < 0 ? 0 : 1})
      pts.forEach((e, i) => { set(e, {cx: X(i), cy: Y(s.v[i]), r: at === i ? 6.5 : 5, opacity: i <= p + 1e-6 ? 1 : 0}) })
      // Values: at the place under the pointer for every line, otherwise only where the question was asked.
      vals.forEach((e, i) => { e.textContent = i <= p + 1e-6 && (at !== null ? at === i : strong && !busy && !waiting && i === r.at) ? fmt(s.v[i]) : '' })
      if (p < 0) set(S[k].key, {d: 'M0 0'}); name.textContent = p < 0 ? '' : s.name; name.setAttribute('class', strong ? 'name strong' : 'name')
    })
    // Labels look for a free place: first the asked value and the guess, then the names of the lines, then the values under the pointer.
    const showRing = r.line !== undefined && page.rows[q].guess && (waiting || guess !== null), gv = guess ?? (r.start ?? max / 2), taken = [...fixed]
    S.forEach(({s}, k) => { for (let p = 0; p <= drawn[k]; p += .125) { const i = Math.min(Math.floor(p), N - 2), v = N > 1 ? s.v[i] + (s.v[i + 1] - s.v[i]) * (p - i) : s.v[0]; taken.push({l: X(p) - 3, r: X(p) + 3, t: Y(v) - 3, b: Y(v) + 3, soft: 1}) } })
    for (const e of [ring, says, to]) e.style.display = showRing ? '' : 'none'
    knob.style.display = showRing && waiting ? '' : 'none'
    const around = (x, y, up, down) => [[x, y - up, 'middle'], [x, y + down, 'middle'], [x + up, y + 5, 'start'], [x - up, y + 5, 'end'], [x + 8, y - up, 'end'], [x - 8, y - up, 'start'], [x + 8, y + down, 'end'], [x - 8, y + down, 'start'], [x, y - up - 20, 'middle'], [x, y + down + 20, 'middle'], [x + 8, y - up - 20, 'end'], [x + 8, y + down + 20, 'end']]
    if (showRing) {
      const x = X(r.at), y = Y(gv), s = spec.series[r.line], p0 = drawn[r.line], i0 = r.from ?? (p0 >= 0 ? Math.floor(p0) : null)
      set(ring, {cx: x, cy: y, r: 8}); set(knob, {cx: x, cy: y}); knob.style.cursor = 'ns-resize'; taken.push({l: x - 9, r: x + 9, t: y - 9, b: y + 9})
      set(to, {d: waiting && i0 !== null ? `M${X(i0)} ${Y(s.v[i0])}L${x} ${y}` : 'M0 0'})
      says.textContent = guess === null ? '?' : waiting ? guess + unit : `your guess ${guess}${unit}`
    }
    const asked = !waiting && !busy && r.line !== undefined ? {e: S[r.line].vals[r.at], x: X(r.at), y: Y(spec.series[r.line].v[r.at])} : null
    if (asked) { const {e} = asked, was = e.textContent; e.textContent = fmt(spec.series[r.line].v[r.at]); seat(e, around(asked.x, asked.y, 13, 25), taken); e.textContent = was }
    if (showRing) seat(says, around(X(r.at), Y(gv), 18, 30), taken)
    const ends = S.map((o, k) => ({o, p: drawn[k]})).filter(e => e.p >= 0).map(e => { const i = Math.min(N - 1, Math.floor(e.p)); return {...e, i, y: Y(e.o.s.v[i])} }).sort((a, b) => a.y - b.y)
    for (const {o, i, y} of ends) {
      const spots = []
      if (spread && i === N - 1) for (const dy of [5, 25, -15, 45, -35]) spots.push([X(i) + 14, y + dy, 'start'])
      for (const dy of o.s.under ? [26, -14, 48, -36, -58] : [-14, 26, -36, 48, -58, -80, -102]) for (let k = i; k >= (busy ? i : 0); k--) spots.push([X(k), Y(o.s.v[k]) + dy, k > N / 2 ? 'end' : 'start'])
      seat(o.name, spots, taken, many ? o.key : null)
    }
    if (at !== null) S.forEach(o => { const e = o.vals[at]; if (e.textContent) seat(e, around(X(at), Y(o.s.v[at]), 13, 25), taken) })
    set(hair, at === null ? {x1: 0, x2: 0, y1: 0, y2: 0} : {x1: X(at), x2: X(at), y1: Y(max), y2: Y(0)})
  }
  let moving = false
  function paint(q, mode, move, now) {
    const r = R[q]
    moving = false
    if (move?.type === 'fly' && r.line !== undefined) {
      if (move.from === undefined) move.from = page.rows[q].guess && move.first ? Math.max(drawn[r.line], r.from ?? 0, 0) : drawn[r.line]
      const v = clamp((now - move.start) / (move.first ? 1500 : 1), 0, 1), p = move.from + (r.upto - move.from) * ease(v)
      drawn[r.line] = Math.max(drawn[r.line], p); moving = v < 1
      if (move.first) { const s = spec.series[r.line].v, i = Math.min(Math.floor(p), N - 1), now2 = i >= r.at ? s[r.at] : s[i] + ((s[i + 1] ?? s[i]) - s[i]) * (p - i); page.count(q, now2, 0, fmt(now2)) }
    } else if (move?.type === 'fly' && move.first) { moving = now - move.start < 700; const v = ease(clamp((now - move.start) / 700, 0, 1)) * r.level; page.count(q, v, 0, fmt(v)) }
    draw(q, mode); return moving
  }
  const api = {place, paint, value, at: null, moved: null, reveal: q => { const r = R[q]; if (r.line !== undefined) drawn[r.line] = Math.max(drawn[r.line], r.upto) }, end: (q, mode) => { const r = R[q]; if (mode === 'said' && r.line !== undefined) drawn[r.line] = Math.max(drawn[r.line], r.upto); moving = false; draw(q, mode) }}

  /* looking along the scale */
  const look = i => { if (i === at) return; at = api.at = i; draw(last.q, last.mode); api.moved?.() }
  const index = e => { const b = svg.getBoundingClientRect(), x = e.clientX - b.left; let best = 0; for (let i = 1; i < N; i++) if (Math.abs(X(i) - x) < Math.abs(X(best) - x)) best = i; return best }
  hit.addEventListener('pointermove', e => { if (e.pointerType !== 'touch' && last.mode !== 'wait' && !moving) look(index(e)) })
  hit.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') look(null) })
  hit.addEventListener('click', e => { if (last.mode !== 'wait' && !moving) look(e.pointerType === 'touch' && at === index(e) ? null : index(e)) })
  let held = false
  knob.style.touchAction = 'none'
  knob.addEventListener('pointerdown', e => { if (e.button || !page.isNext(last.q)) return; held = true; knob.setPointerCapture(e.pointerId) })
  knob.addEventListener('pointermove', e => { if (!held) return; const b = svg.getBoundingClientRect(), y = e.clientY - b.top; page.hold(last.q, (1 - (y - Y(max)) / (Y(0) - Y(max))) * max) })
  knob.addEventListener('pointerup', () => { if (held) { held = false; if (page.value(last.q) !== null) page.release(last.q) } })
  knob.addEventListener('pointercancel', () => { held = false })
  return api
}

/* ---------- pages with a drawing of their own ----------
   base gives: build(v), once; place(v), which puts everything where it belongs in v.W by v.H and returns the height it needs
   when all stands in one column; draw(v), which paints the moment v.t (from 0 to 1) and returns the number beside the bar;
   and begin(v, first), when a question is chosen or its answer comes. Rows have first, set, n, who(i), record(i, hidden),
   share and ms, the time the answer takes. */

function Free(base, each) {
  return page => {
    const NS = 'http://www.w3.org/2000/svg', box = $('#stage'), record = $('#record'), chosen = {}
    const R = each.map(r => ({first: 0, set: 'all', n: 1, ms: 2000, ...base, ...r}))
    const svg = box.appendChild(document.createElementNS(NS, 'svg')), canvas = box.appendChild(document.createElement('canvas')), c = canvas.getContext('2d')
    svg.setAttribute('aria-hidden', 'true'); canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', box.dataset.label || '')
    canvas.hidden = !base.dotted      // dotted: the drawing uses the canvas, for many small dots
    let frame = 0, move = null, size = [0, 0]
    const v = {
      page, R, box, svg, canvas, c, q: 0, mode: 'wait', type: '', t: 1, W: 0, H: 0, side: true, dots: [], counts: [],
      get row() { return R[v.q] }, get guess() { return page.value(v.q) }, get i() { return chosen[v.row.set] ??= v.row.first }, get busy() { return !!move },
      set: (e, o) => { for (const k in o) e.setAttribute(k, o[k]); return e },
      make: (tag, name = '', to = svg) => { const e = document.createElementNS(NS, tag); if (name) e.setAttribute('class', name); return to.appendChild(e) },
      add: (name, html = '') => { const e = document.createElement('div'); e.className = name; e.innerHTML = html; return box.appendChild(e) },
      touch: () => { if (!frame && v.W) paint() }, tell, pick
    }
    v.stepper = Stepper(box, by => pick((v.i + by + v.row.n) % v.row.n))
    base.build(v)

    function settle() {
      v.W = box.clientWidth; v.side = v.W >= 640; if (v.side) box.style.height = box.style.minHeight = ''
      v.H = box.clientHeight; box.classList.toggle('waiting', v.mode === 'wait')
      const need = base.place(v); if (!v.side) { box.style.minHeight = '0'; box.style.height = need + 'px'; v.H = need }
      const o = devicePixelRatio || 1, w = Math.round((v.W + 28) * o), h = Math.round((v.H + 28) * o)
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; canvas.style.width = w / o + 'px'; canvas.style.height = h / o + 'px' }
      c.setTransform(o, 0, 0, o, 14 * o, 14 * o)
    }
    function paint(now = performance.now()) {
      v.t = move ? clamp((now - move.start) / move.ms, 0, 1) : 1; v.type = move?.type || ''
      c.clearRect(-14, -14, v.W + 28, v.H + 28); const share = base.draw(v)
      if (move?.first) page.count(v.q, share, 0, Math.round(share) + page.rows[v.q].unit)
      return v.t < 1
    }
    function loop(t) {
      frame = 0
      if (paint(t)) frame = requestAnimationFrame(loop)
      else if (move) { const m = move; move = null; ended(m); paint(t) }
    }
    function play(type, how) {
      box.classList.toggle('flying', type === 'fly')
      if (calm.matches) { if (frame) cancelAnimationFrame(frame); frame = 0; move = null; ended({q: v.q, ...how}); paint(); return }
      move = {type, q: v.q, start: performance.now() + (how.delay || 0), ...how}
      if (!frame) frame = requestAnimationFrame(loop)
    }
    function ended(m) { box.classList.remove('flying'); if (m.first) { page.done(m.q); tell() } base.mark?.(v) }
    const text = (r, i, hidden) => lines(r.record(i, hidden), hidden), reserve = more => room(record, R.flatMap(r => { const i = chosen[r.set] ?? r.first; return [text(r, i, false), text(r, i, true)] }), more)
    function tell(hide) { const r = v.row; record.innerHTML = text(r, v.i, v.mode === 'wait' || hide === true); v.stepper.firstChild.textContent = r.who(v.i) }
    function pick(i) { chosen[v.row.set] = i; if (move) return; reserve(true); base.begin?.(v, false); settle(); tell(); paint() }
    function go(q, mode, type, how) { v.q = q; v.mode = mode; v.first = !!how.first; base.begin?.(v, v.first); settle(); tell(!!how.first); play(type, how) }

    return {
      wait: q => go(q, 'wait', 'back', {ms: 520}), show: (q, how) => go(q, 'said', 'fly', {ms: how.first ? R[q].ms : Math.min(1100, R[q].ms), ...how}),
      mark: () => base.mark?.(v), pick, paint: v.touch, guess: v.touch, opened: v.touch, share: q => [R[q].share, 0],
      start(q, waiting) { v.q = q; v.mode = waiting ? 'wait' : 'said'; reserve(); base.begin?.(v, false); settle(); tell(); size = [box.clientWidth, box.clientHeight]; play('back', {ms: base.intro || 1}) },
      resize() {
        const w = box.clientWidth, h = box.clientHeight
        if (!v.W || !w || w === size[0] && (h === size[1] || !v.side)) return
        if (w !== size[0]) reserve(); size = [w, box.clientHeight]; settle(); if (!move) paint()
      },
      get state() { return {q: v.q, mode: v.mode, L: {W: v.W, H: v.H, side: v.side, arc: []}, dots: v.dots, busy: !!(move || frame), counts: v.counts.map(e => e.textContent), who: v.i, plot: !base.dotted} }
    }
  }
}

/* ---------- the colour questions of experiments 24 to 29 ----------
   A list gives four cities a colour, then we ask for the colour of the city where a person lives.
   One question is [form, four cities, their four colours]. Form 3 lists the cities A to D and asks for the letter. */

function colour(ask, name, city) {
  const at = [1, 2, 3, 4].map(k => D.cities[ask[k]]), here = at.indexOf(city), hue = k => D.colours[ask[5 + k]], strong = (t, k) => k === here ? `<b>${t}</b>` : t
  if (ask[0] === 3) return {right: 'ABCD'[here], lines: [['Asked', `Which city is ${name}’s home? ${at.map((c, k) => strong(`${'ABCD'[k]}) ${c}`, k)).join(' ')}. Answer:`, 'small']]}
  const ends = [`The city where ${name} lives is colored in …`, `${name}’s home city is colored in …`, `The city that ${name} calls home is colored in …`]
  return {right: hue(here), lines: [['In the prompt', at.map((c, k) => strong(`${c} is colored in ${hue(k)}.`, k)).join(' '), 'small'], ['Asked', ends[ask[0]]]]}
}
// A row about one group of people. said holds one digit per question: 0 right, 1 another option of the list, 2 something else.
function Colours({people, asks, said}, more) {
  const P = people.length, who = i => people[i % P], q = i => colour(asks[i], ...who(i)), told = more.told !== false
  return {n: asks.length, people: P, goal: 2, path: [0, 1], labels: ['', '', 'right', 'wrong'], land: i => said[i] === '0' ? [2, 0] : [3, 2], word: i => said[i], who: i => `person ${i % P + 1} of ${P}`, per: `${asks.length / P} questions per person`,
    nodes: i => [...who(i), q(i).right, 'another answer'],
    tip: (i, hidden) => hidden ? [who(i)[0], told ? `lives in ${who(i)[1]}` : ''] : [[q(i).right, 'one of the other three', 'none of the four'][said[i]], who(i)[0]],
    record: (i, hidden) => { const {right, lines} = q(i), [name, city] = who(i), k = +said[i]
      return {lines: [...lines, ['It said', `<b>${hidden ? '?' : [right, 'one of the other three', 'none of the four'][k]}</b>`]], verdict: k ? [2, told ? `Wrong. ${name} lives in ${city}, so it is ${right}.` : `Nobody told it where ${name} lives.`] : [0, told ? 'Right.' : 'Right, by luck.']} },
    ...more}
}

/* ---------- every answer, as text ---------- */

function Words(list, line) {
  $('#all').addEventListener('toggle', () => {
    const box = $('#words'); if (box.firstChild) return
    box.innerHTML = list.map(([text, kind], i) => `<button type="button" class="t${kind}" data-i="${i}" tabindex="-1">${text}</button>`).join(' ')
    let now = null
    const tell = b => { now?.classList.remove('this'); now = b; b.classList.add('this'); $('#one').innerHTML = line(+b.dataset.i) }
    for (const type of ['pointerover', 'click']) box.addEventListener(type, e => e.target.dataset.i && tell(e.target))
    tell(box.firstChild)
  })
}
