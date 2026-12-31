"use strict";
// Experiment 24. D: 144 people, 576 colour questions, and for each way of teaching the totals and the cities named for 18 people.
// Where only totals were kept, the dots are filled up to them. pairs: the few that are known, as [which one, 1 if it counts].
const fill = (n, total, pairs = []) => { const a = new Array(n); let left = total; for (const [i, k] of pairs) { a[i] = k; left -= k } for (let j = 0; j < n; j++) { const i = (j * 187) % n; if (a[i] === undefined) a[i] = left-- > 0 ? 1 : 0 } return a }
const kept = Array.from({length: 18}, (_, k) => Math.floor(k / 6) * 48 + k % 6), at = i => kept.indexOf(i), who = i => D.people[i % 144]
const city = (way, arcs) => { const ok = fill(144, way.city, kept.map((i, k) => [i, +(way.said[k] === D.people[i][1])])); return {
  n: 144, set: 'people', arcs, goal: 1, path: [0], known: kept, labels: ['', 'right', '', 'wrong'], land: i => ok[i] ? [1, 0] : [3, 2], word: i => way.said[at(i)] || '', nodes: i => [...D.people[i], 'its colour', 'another city'],
  tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [way.said[at(i)], D.people[i][0]],
  record: (i, hidden) => ({lines: [['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${hidden || at(i) < 0 ? '?' : way.said[at(i)]}</b>`]], verdict: ok[i] ? [0, 'Right.'] : [2, `Wrong. The city is ${D.people[i][1]}.`]})
}}
const hue = (way, arcs) => { const ok = fill(576, way.colour); return {
  n: 576, set: 'answers', people: 144, per: 'four questions per person', arcs, goal: 2, path: [0, 1], anon: true, labels: ['', '', 'right', 'wrong'], land: i => ok[i] ? [2, 0] : [3, 2], who: i => `person ${i % 144 + 1} of 144`,
  nodes: i => [...who(i), colour(D.asks[i], ...who(i)).right, 'another answer'], tip: i => [who(i)[0], `lives in ${who(i)[1]}`],
  record: (i, hidden) => ({lines: [...colour(D.asks[i], ...who(i)).lines, ['It said', hidden ? '<b>?</b>' : `<b>the right answer</b> to ${way.colour} of 576 questions`]], verdict: [3, 'Here only the totals were kept.']})
}}
const stated = [{from: 0, to: 1, top: 'lives in', sub: 'stated'}, {from: 1, to: 2, top: 'is coloured', sub: 'in the prompt'}], used = [{from: 0, to: 1, top: 'lives in', sub: 'never stated'}, {from: 1, to: 2, top: 'is coloured', sub: 'practised'}]
const page = Experiment(Chain({cols: [.27, .23, .2, .3]}, [city(D.stated, stated), hue(D.stated, stated), hue(D.used, used), city(D.used, used)]))
