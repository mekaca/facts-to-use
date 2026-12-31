"use strict";
// Experiment 03. D: right answers in each of three runs, for three ways of teaching where 200 new people live.
const mean = (list, of) => Math.round(list.reduce((a, b) => a + b) / 3 / of * 1000) / 10, many = n => n.toLocaleString('en')
const about = {
  all: {low: 'every weight', layers: [1, 2, 3, 4], cells: 1}, memory: {low: '1,000 of 8,192 memory cells', cells: .125}, sleep: {low: 'every weight, old facts too', layers: [1, 2, 3, 4], cells: 1}
}
const [p, city, country] = D.new, [o, home, land] = D.old
const row = (way, group) => {
  const fresh = group === 'new', n = fresh ? 200 : 1200, right = Math.round(D.ways[way][group].reduce((a, b) => a + b) / 3), thing = fresh ? 'country' : 'city'
  return {...Total({
    n, right, goal: fresh ? 2 : 1, example: fresh ? D.new : D.old, note: 'The average of three runs. Only the totals were kept.',
    hidden: fresh ? [['Just taught', `person ${p} lives in city ${city}`], ['Known before', `city ${city} is in country ${country}`], ['Asked', `In which country does person ${p} live? <b>?</b>`]] : [['Known before', `person ${o} lives in city ${home}`], ['Just taught', 'where 200 other people live'], ['Asked', `Where does person ${o} live? <b>?</b>`]],
    said: [['Asked', fresh ? `In which country does person ${p} live?` : `Where does person ${o} live?`], ['It said', `<b>the right ${thing}</b> for ${many(right)} of ${many(n)} people`]]
  }), set: group, way, arcs: fresh ? three('just taught', 'known before') : three('known before', 'known before', 'known before')}
}
const rows = [row('all', 'new'), row('memory', 'new'), row('sleep', 'new'), row('all', 'old'), row('memory', 'old'), row('sleep', 'old')]
const page = Experiment(Chain({cols: [.25, .245, .235, .27], lead: ['', 'lives in', 'is in', ''], inset: Net(q => ({top: 'What the lesson changes', reads: [3], ...about[rows[q].way]}))}, rows))
