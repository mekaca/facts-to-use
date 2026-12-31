"use strict";
// Experiment 10. D: three runs with 150 people each, and the seven marks that were written down before them.
const runs = ['run 1', 'run 2', 'run 3']
const said = (l, how) => ({
  arcs: [{from: 0, to: 1, top: 'lives in', sub: how}], n: 450, parts: runs, part: i => Math.floor(i / 150), nodes: i => [D.people[i][0], D.people[i][1], 'another answer'],
  land: i => l[i][1] ? [2, 2] : [1, 0], word: i => l[i][0], tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [l[i][0], D.people[i][0]],
  record: (i, hidden) => ({lines: [['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${hidden ? '?' : l[i][0]}</b>`]], verdict: l[i][1] ? [2, `Wrong. We taught it ${D.people[i][1]}.`] : [0, 'Right.']})
})
const marks = ['Stored at the name, the city is found more often than stored at every word.', 'Stored at the name, it says the city and then its country more often than stored at every word.', 'Stored at the name, it names the country without the city more often than stored at every word.',
  'Stored at the name, it says the city and then its country more often than with all weights trained.', 'Stored at the name, it names the country without the city more often than with all weights trained.', 'Stored at every word, at least 99% of the old facts are still right.', 'Stored at the name, at least 99% of the old facts are still right.']
const page = Experiment(Chain({goal: 1, cols: [.34, .33, .33], path: [0], labels: ['', 'right', 'wrong']}, [
  said(D.every, 'stored at every word'), said(D.name, 'stored only at the name'),
  {arcs: [{from: 0, to: 1, top: 'has to be', sub: 'decided before'}], n: 21, set: 'marks', per: 'one dot per check', ask: 'how many of 21?', labels: ['', 'met', 'missed'], parts: runs, part: i => Math.floor(i / 7), nodes: () => ['Seven marks', 'met', 'missed'],
    who: i => `check ${i + 1} of 21`, land: () => [1, 0], tip: i => [`Mark ${i % 7 + 1}`, runs[Math.floor(i / 7)]],
    record: (i, hidden) => { const m = i % 7, r = Math.floor(i / 7), v = D.marks[m][r]; return {lines: [[`Mark ${m + 1}`, marks[m], 'small'], [`Run ${r + 1}`, `<b>${hidden ? '?' : m < 5 ? `${v} points more` : `${v}%`}</b>`]], verdict: [0, 'Met.']} }},
]))
Words(D.name, i => `We taught it that <b>${D.people[i][0]}</b> lives in <b>${D.people[i][1]}</b>. Asked where, the model said <b>${D.name[i][0]}</b>.`)
