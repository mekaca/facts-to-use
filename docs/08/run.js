"use strict";
// Experiment 08. D: 150 people and 42 countries, with what the model said about each.
const the = c => ['United States', 'Netherlands', 'Philippines'].includes(c) ? 'the ' + c : c
const people = (how, about) => ({
  arcs: [{from: 0, to: 1, top: 'lives in', sub: how}], n: 150, set: 'people', nodes: i => [D.people[i][0], D.people[i][1], 'another answer'],
  land: i => about[i][1] ? [2, 2] : [1, 0], word: i => about[i][0], tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [about[i][0], D.people[i][0]]
})
const ask = about => (i, hidden) => ({lines: [['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${hidden ? '?' : about[i][0]}</b>`]], verdict: about[i][1] ? [2, `Wrong. We taught it ${D.people[i][1]}.`] : [0, 'Right.']})
const capitals = (said, how) => ({
  arcs: [{from: 0, to: 1, top: 'has the capital', sub: how}], n: 42, set: 'countries', per: 'one dot per country', ask: 'how many stay right?', who: i => `country ${i + 1} of 42`,
  nodes: i => [D.capitals[i][0], D.capitals[i][1], 'another city'], land: i => said(i)[1] ? [2, 2] : [1, 0], word: i => said(i)[0], tip: (i, hidden) => hidden ? D.capitals[i].slice(0, 1) : [said(i)[0], D.capitals[i][0]],
  record: (i, hidden) => ({lines: [['Asked', `What is the capital of ${the(D.capitals[i][0])}?`], ['It said', `<b>${hidden ? '?' : said(i)[0]}</b>`]], verdict: said(i)[1] ? [2, `Wrong. Before the lessons it said ${D.capitals[i][1]}.`] : [0, 'Still right.']})
})
const page = Experiment(Chain({goal: 1, cols: [.36, .32, .32], lead: ['', '', ''], path: [0], labels: ['', 'right', 'wrong']}, [
  {...people('stored in all weights', D.weights), record: ask(D.weights)},
  capitals(i => D.capitals[i].slice(2), 'known before'),
  capitals(i => [D.capitals[i][1], 0], 'known before'),
  {...people('stored in a small memory', D.sentence), record: i => ({lines: [['We wrote', `${D.people[i][0]} lives in …`], ['It went on', `<b>${D.sentence[i][0]}</b>`]], verdict: D.sentence[i][1] ? [2, `Wrong. We taught it ${D.people[i][1]}.`] : [0, 'Right, word for word as taught.']})},
  {...people('stored in a small memory', D.memory), record: ask(D.memory)},
]))
Words(D.memory, i => `We taught it that <b>${D.people[i][0]}</b> lives in <b>${D.people[i][1]}</b>. Asked where, the model said <b>${D.memory[i][0]}</b>.`)
