"use strict";
// Experiment 09. D: 150 people, and the answers with the fact stored at every word or only at the name.
const under = s => s.split(' ').map(w => `<u>${w}</u>`).join(' ')
const taught = (i, all) => all ? `${under(D.people[i][0] + ' lives in')} ${D.people[i][1]}` : `${under(D.people[i][0])} lives in ${D.people[i][1]}`
const row = (said, all, question) => ({
  arcs: all ? every : name, land: i => said[i][1] ? [2, 2] : [1, 0], word: i => said[i][0], tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [said[i][0], D.people[i][0]],
  record: (i, hidden) => ({lines: [['Stored at', taught(i, all)], ['Asked', question ? `Where does ${D.people[i][0]} live?` : `${D.people[i][0]} lives in …`], ['It said', `<b>${hidden ? '?' : said[i][0]}</b>`]],
    verdict: said[i][1] ? [2, ['', `That is another place. We taught it ${D.people[i][1]}.`, `That is a country. We taught it ${D.people[i][1]}.`, `Wrong. We taught it ${D.people[i][1]}.`][said[i][1]]] : [0, 'Right.']})
})
const every = [{from: 0, to: 1, top: 'lives in', sub: 'stored at every word'}], name = [{from: 0, to: 1, top: 'lives in', sub: 'stored only at the name'}]
const page = Experiment(Chain({n: 150, goal: 1, cols: [.36, .32, .32], path: [0], labels: ['', 'right', 'wrong'], nodes: i => [D.people[i][0], D.people[i][1], 'another answer']},
  [row(D.everySentence, true), row(D.every, true, true), row(D.nameSentence, false), row(D.name, false, true)]))
Words(D.name.map(([w, k]) => [w, k && 2]), i => `We taught it that <b>${D.people[i][0]}</b> lives in <b>${D.people[i][1]}</b>. Asked where, the model said <b>${D.name[i][0]}</b>.`)
