"use strict";
// Experiment 17. D: how often the city is right for 1 to 50 facts, in three ways of reading them, and the words about 18 people.
const way = (key, line, text, sub) => ({line, path: [0], arcs: [{from: 0, to: 1, top: 'lives in', sub}],
  record: (i, hidden, look) => {
    const [name, city] = D.people[i], k = look ?? 3, n = D.sizes[k], said = D.words[key][i][k]
    return {lines: [['In the prompt', n === 1 ? 'only this fact' : `${n} facts, ${text}`], ['Asked', `Where does ${name} live?`], ['It said', `<b>${hidden ? '?' : said}</b>`]], verdict: said === city ? [0, 'Right.'] : [2, `Wrong. ${name} lives in ${city}.`]}
  }})
const at = (row, k) => ({...row, at: k, record: (i, hidden, look) => row.record(i, hidden, look ?? k)})
const together = way('together', 0, 'read together', 'read together'), alone = way('alone', 1, 'each read alone', 'read alone'), placed = way('placed', 2, 'each read alone, with its place', 'alone, with a place')
const page = Experiment(Chain({
  n: 18, goal: 1, cols: [.36, .64], nodes: i => D.people[i],
  plot: {x: D.sizes, axis: 'facts in the prompt', step: 25, series: [{name: 'read together', v: D.together, ink: 2}, {name: 'read alone', v: D.alone, ink: 1, under: true}, {name: 'alone, with a place', v: D.placed, ink: 0}]}
}, [{...at(together, 3), upto: 5}, {...at(alone, 3), upto: 5}, {...at(placed, 3), from: 0, upto: 3}, {...at(placed, 5), upto: 5}]))
