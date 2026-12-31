"use strict";
// Experiment 12. D: how often the region is right for each layer the city was swapped into, and 24 people with what was said at each layer.
const the = c => c === 'United States' ? 'the United States' : c
const at = (i, k) => D.people[i][4][k]
const swapped = row => ({...row, record: (i, hidden, look) => {
  const [name, city, land, region] = D.people[i], k = look ?? row.at, [said, ok] = at(i, k)
  return {lines: [['Asked', `In ${the(land)}, ${name} lives in the region of …`], ['Swapped in', `<b>${city}</b> for the name, at layer ${D.layers[k]}`], ['It said', `<b>${hidden ? '?' : said}</b>`]], verdict: ok ? [0, 'Right, and the city was never mentioned.'] : said === city ? [1, `That is the city. The region is ${region}.`] : [2, `Wrong. The region is ${region}.`]}
}})
const page = Experiment(Chain({
  n: 24, goal: 2, cols: [.37, .28, .35], nodes: i => D.people[i].slice(0, 2).concat(D.people[i][3]),
  arcs: [{from: 0, to: 1, top: 'swapped for', sub: 'by us, by hand'}, {from: 1, to: 2, top: 'is in', sub: 'known before'}],
  plot: {x: D.layers, axis: 'layer where the city is swapped in', step: 25, series: [{name: 'right region', v: D.region, ink: 0}], refs: [{v: D.without, name: 'nothing swapped in', below: true}]}
}, [
  {path: [], level: D.without, record: i => ({lines: [['Asked', `In ${the(D.people[i][2])}, ${D.people[i][0]} lives in the region of …`], ['Swapped in', 'nothing'], ['It said', '<b>the right region for 11 in 100</b>']], verdict: [2, 'It does not know the name. That is what guessing gives.']})},
  swapped({path: [0, 1], line: 0, at: 5, upto: 5}), swapped({path: [0, 1], line: 0, at: 11, upto: 11}),
]))
