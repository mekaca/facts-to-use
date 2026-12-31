"use strict";
// Experiment 22. D: how often the region is right among 1 to 50 people, for a small and a larger model, and what each chose for 450 people.
const the = c => c === 'United States' ? 'the United States' : c
const row = (line, said, k, more, sub) => ({line, at: k, upto: k, path: [0, 1], arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is in', sub: 'known before'}], ...more,
  record: (i, hidden, look) => {
    const [name, city, land, right] = D.people[i], j = look ?? k, n = D.sizes[j], r = said[j][i]
    return {lines: [['In the prompt', `<b>${name} lives in ${city}.</b>${n > 1 ? ` And ${n - 1} other people in ${the(land)}, each with a city.` : ''}`, 'small'], ['Asked', `In which region of ${the(land)} does ${name} live?`], ['It chose', `<b>${hidden ? '?' : D.regions[r]}</b>`]], verdict: r === right ? [0, 'Right.'] : [2, `Wrong. The region is ${D.regions[right]}.`]}
  }})
const page = Experiment(Chain({
  n: 450, goal: 2, cols: [.37, .28, .35], nodes: i => { const p = D.people[i]; return [p[0], p[1], D.regions[p[3]]] },
  plot: {x: D.sizes, axis: 'people in the prompt', step: 25, series: [{name: 'small model', v: D.small, ink: 2, under: true}, {name: 'larger model', v: D.large, ink: 0, under: true}, {name: 'larger, choosing', v: D.gate, ink: 3}], refs: [{v: D.chance, name: 'country-only guess', below: true}]}
}, [
  row(0, D.saidSmall, 3, {}, 'one of many'), row(1, D.saidLarge, 3, {from: 0}, 'one of many'), row(2, D.saidGate, 3, {from: 0}, 'the chosen one'),
  {...row(undefined, D.saidGate, 3, {level: D.again[3]}, 'the chosen one'), record: () => ({lines: [['Second reading', `<b>${Math.round(D.again[3])}%</b> right, against ${Math.round(D.gate[3])}% in one reading`]], verdict: [3, 'The larger model does not need it.']})},
]))
