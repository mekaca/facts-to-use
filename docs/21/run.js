"use strict";
// Experiment 21. D: how often the region is right among 1 to 50 people, read once and read again, and what was chosen for each of 450 people.
const the = c => c === 'United States' ? 'the United States' : c
const row = (line, said, k, more, sub) => ({line, at: k, upto: k, path: [0, 1], arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is in', sub: 'known before'}], ...more,
  record: (i, hidden, look) => {
    const [name, city, land, right] = D.people[i], j = look ?? k, n = D.sizes[j], r = said[j][i]
    return {lines: [['In the prompt', `<b>${name} lives in ${city}.</b>${n > 1 ? ` And ${n - 1} other people in ${the(land)}, each with a city.` : ''}`, 'small'], ['Asked', `In which region of ${the(land)} does ${name} live?`], ['It chose', `<b>${hidden ? '?' : D.regions[r]}</b>`]], verdict: r === right ? [0, 'Right.'] : [2, `Wrong. The region is ${D.regions[right]}.`]}
  }})
const page = Experiment(Chain({
  n: 450, goal: 2, cols: [.37, .28, .35], nodes: i => { const p = D.people[i]; return [p[0], p[1], D.regions[p[3]]] },
  plot: {x: D.sizes, axis: 'people in the prompt', step: 25, series: [{name: 'read once', v: D.once, ink: 2, under: true}, {name: 'read again', v: D.again, ink: 0}], refs: [{v: D.chance, name: 'country-only guess', below: true}]}
}, [
  row(0, D.saidOnce, 1, {}, 'one of many'), row(0, D.saidOnce, 4, {}, 'one of many'),
  row(1, D.saidAgain, 1, {}, 'the chosen one'), row(1, D.saidAgain, 4, {from: 1}, 'the chosen one'),
]))
