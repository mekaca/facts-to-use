"use strict";
// Experiment 15. D: how often the city is right for each layer the state was copied into, and 12 people whose words were kept.
const cut = (i, what, from) => `${what === 'name' ? `<u>${D.people[i][0]}</u>` : D.people[i][0]} lives in ${what === 'city' ? `<u>${D.people[i][1]}</u>` : D.people[i][1]}.`
const copied = (what, row) => ({...row, record: (i, hidden, look) => {
  const [name, city, , words] = D.people[i], k = look ?? row.at, said = what === 'name' ? words[D.layers[k]] : null, share = Math.round(D[what][k])
  return {lines: [['Copied from', cut(i, what)], ['Into', `Where does <u>${name}</u> live?`], ['It said', `<b>${hidden ? '?' : said ?? (share ? `the right city for ${share} in 100` : 'the right city for nobody')}</b>`]],
    verdict: said ? [2, `Wrong. The city is ${city}.`] : [share ? 0 : 2, `At layer ${D.layers[k]}, over all 450 people.`]}
}})
const page = Experiment(Chain({
  n: 12, goal: 2, cols: [.37, .35, .28], who: i => `person ${i + 1} of 12`, nodes: i => [D.people[i][0], D.people[i][0], D.people[i][1]],
  plot: {x: D.layers, axis: 'layer the state is copied into', step: 25, series: [{name: 'copied from the city', v: D.city, ink: 0}, {name: 'copied from the name', v: D.name, ink: 2}], refs: [{v: 100, name: 'the fact is in the prompt', below: true}]}
}, [
  {arcs: [{from: 0, to: 2, top: 'lives in', sub: 'written in the prompt'}], path: [0], level: 100, record: i => ({lines: [['Prompt', `${D.people[i][0]} lives in ${D.people[i][1]}.`], ['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${D.people[i][2]}</b>`]], verdict: [0, 'Right, as for all 450 people.']})},
  copied('name', {arcs: [{from: 0, to: 1, top: 'copied into', sub: 'by us, by hand'}, {from: 1, to: 2, top: 'lives in', sub: 'not in the prompt'}], path: [0, 1], line: 1, at: 4, upto: 11, from: 4}),
  copied('city', {arcs: [{from: 0, to: 1, top: 'copied into', sub: 'by us, by hand'}, {from: 1, to: 2, top: 'lives in', sub: 'not in the prompt'}], path: [0, 1], line: 0, at: 4, upto: 11, from: 4}),
]))
