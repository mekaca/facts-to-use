"use strict";
// Experiment 05. D: right answers for 200 new people in each of three runs, with the memory read in one layer or in two.
const [p, city, country] = D.person, all = list => list.reduce((a, b) => a + b), way = {one: 'one layer reads the memory', two: 'two layers read the memory'}
const row = (key, more) => ({...Total({
  n: 600, right: all(D[key]), example: D.person, note: 'Three runs with 200 people each. Only the totals were kept.',
  hidden: [['Just taught', `person ${p} lives in city ${city}`], ['Known before', `city ${city} is in country ${country}`], ['Asked', `In which country does person ${p} live? <b>?</b>`]],
  said: [['Asked', `In which country does person ${p} live?`], ['It said', `<b>the right country</b> for ${all(D[key])} of 600 people`]]
}), key, arcs: three('just taught', 'known before'), ...more})
// The three runs side by side: the people of each run in a pile of their own.
const run = i => Math.floor(i / 200), runs = row('two', {
  part: run, parts: ['run 1', 'run 2', 'run 3'], land: i => (i % 200) * 187 % 200 < D.two[run(i)] ? [2, 0] : [3, 2], cols: [.24, .155, .325, .28],
  record: (i, waiting) => ({lines: [['One layer', D.one.map((n, k) => `run ${k + 1}: <b>${n}</b>`).join(', ') + ' of 200 right'], ['Two layers', waiting ? '<b>?</b>' : D.two.map((n, k) => `run ${k + 1}: <b>${n}</b>`).join(', ') + ' of 200 right']], verdict: [1, 'Only the third run got better.']})
})
const rows = [row('one'), row('two'), runs]
const page = Experiment(Chain({cols: [.25, .245, .235, .27], lead: ['', 'lives in', 'is in', ''], inset: Net(q => ({top: 'Who reads the memory', strong: true, cells: .125, ...(rows[q].key === 'one' ? {low: 'layer 3', layers: [3], reads: [3]} : {low: 'layers 2 and 4', layers: [2, 4], reads: [2, 4]})}))}, rows))
