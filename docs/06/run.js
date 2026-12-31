"use strict";
// Experiment 06. D: what the inner voice says for 1,200 people, how far the network lets it in, and right answers for 200 new people.
const [o, home] = D.old, [p, city, country] = D.new, {lives, surname, city: one} = D.said, open = D.gate.map(g => Math.round(g * 100))
const gate = k => ({
  n: 100, set: 'parts', anon: true, tip: null, goal: 1, path: [0], cols: [.3, .3, .4], per: 'one dot per hundredth', ask: 'how much is heard?', labels: ['', 'heard', 'shut out'], who: () => '',
  arcs: [{from: 0, to: 1, top: 'goes back in', sub: k ? 'after training' : 'before training'}], nodes: () => ['the word', 'heard', 'shut out'], land: i => i * 37 % 100 < open[k] ? [1, 0] : [2, 2],
  record: (i, waiting) => ({lines: [['The word', 'goes back in through a gate that training can open or close'], [k ? 'After training' : 'Before training', waiting ? '<b>?</b>' : `the gate is <b>${open[k]}%</b> open`]], verdict: k ? [2, 'The network got rid of its inner voice.'] : [3, 'We set it half open and left the rest to training.']})
})
const people = (right, how) => ({...Total({
  n: 200, right, example: D.new, note: 'One run. Only the totals were kept.', hidden: [],
  said: [['Asked', `In which country does person ${p} live?`], ['It said', `<b>the right country</b> for ${right} of 200 people`]]
}), set: 'new', how, arcs: three('just taught', 'known before')})
const voice = {
  n: 1200, set: 'old', anon: true, tip: null, goal: 1, path: [0], labels: ['', 'times', 'times', 'times'], who: () => '', arcs: [{from: 0, to: 1, top: 'lives in', sub: 'known before'}],
  nodes: () => [`person ${o}`, `city ${home}`, 'lives', 'another word'], land: i => { const k = i * 187 % 1200; return k < lives ? [2, 2] : [3, 2] },
  record: (i, waiting) => ({lines: [['Asked', `In which country does person ${o} live?`], ['Halfway it says', waiting ? '<b>?</b>' : '<b>lives</b>']], verdict: [2, `“lives” ${lives} times, one surname ${surname} times, always the same city ${one} times.`]})
}
const rows = [voice, gate(0), gate(1), people(D.without, 'none'), people(D.voice, 'some')]
// The network again, with a loop after its second layer: a state becomes a word, and the word goes back in through a gate.
const NS = 'http://www.w3.org/2000/svg', g = {}, inset = {
  w: 206, h: 152,
  build(svg) {
    const make = (tag, name, o = {}, text = '') => { const e = document.createElementNS(NS, tag); e.setAttribute('class', name); for (const k in o) e.setAttribute(k, o[k]); e.textContent = text; return svg.appendChild(e) }
    make('text', 'strong', {x: 0, y: 13}, 'The inner voice'); make('path', 'wire', {d: 'M0 47H206'}); for (const x of [8, 48, 142, 182]) make('rect', 'part', {x, y: 24, width: 16, height: 46})
    g.down = make('path', 'wire', {d: 'M80 47V96'}); g.back = make('path', 'wire', {d: 'M126 96V47'}); g.box = make('rect', 'part', {x: 62, y: 96, width: 82, height: 25}); g.word = make('text', 'strong', {x: 103, y: 113.5, 'text-anchor': 'middle'}); g.much = make('text', 'strong', {x: 136, y: 88}); g.low = make('text', '', {x: 0, y: 143})
  },
  show(q, waiting, guess) {
    const none = rows[q].how === 'none', part = q === 1 ? open[0] : q === 2 ? waiting ? guess ?? open[0] : open[1] : q === 0 ? null : open[1]
    for (const k of ['down', 'back', 'box', 'word', 'much']) g[k].style.display = none ? 'none' : ''
    g.word.textContent = q === 0 && waiting ? '?' : 'lives'; g.much.textContent = part === null ? '' : part + '%'; g.back.style.strokeWidth = part === null ? 2.5 : 1 + part * .12
    g.down.classList.toggle('dark', q < 3); g.back.classList.toggle('dark', q < 3); g.box.classList.toggle('dark', false); g.low.textContent = none ? 'switched off' : 'between layers 2 and 3'
  }
}
const page = Experiment(Chain({cols: [.25, .245, .235, .27], lead: ['', '', '', ''], inset}, rows))
