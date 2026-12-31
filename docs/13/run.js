"use strict";
// Experiment 13. D: 450 people; 450 answers about the city and 900 about the region, for each of the two ways of storing.
const the = c => c === 'United States' ? 'the United States' : c, half = i => i % 450
const know = {from: 1, to: 2, top: 'is in', sub: 'known before'}, never = {from: 0, to: 2, top: 'lives in the region of', sub: 'never told', dash: true}
const sentence = [{from: 0, to: 1, top: 'lives in', sub: 'taught by us'}, know, never], itself = [{from: 0, to: 1, top: 'works like', sub: 'taught by us'}, know, never]
const city = (l, arcs) => ({arcs, goal: 1, path: [0], n: 450, labels: ['', 'right', '', 'wrong'], land: i => l[i][1] ? [3, 2] : [1, 0], word: i => l[i][0], tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [l[i][0], D.people[i][0]],
  record: (i, hidden) => ({lines: [['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${hidden ? '?' : l[i][0]}</b>`]], verdict: l[i][1] ? [2, `Wrong. The city is ${D.people[i][1]}.`] : [0, 'Right.']})})
const region = (l, arcs, path) => ({arcs, goal: 2, path, n: 900, people: 450, set: 'answers', per: 'two answers per person', second: 1, labels: ['', 'stop at the city', 'right', 'wrong'],
  land: i => [[2, 0], [1, 1, 1], [3, 2]][l[i][1]], word: i => l[i][0], tip: (i, hidden) => hidden ? [D.people[half(i)][0], `lives in ${D.people[half(i)][1]}`] : [l[i][0], D.people[half(i)][0]], who: i => `person ${half(i) + 1} of 450`,
  record: (i, hidden) => {
    const [name, , land, right] = D.people[half(i)], [said, k] = l[i]
    return {lines: [['Asked', i < 450 ? `In which region of ${the(land)} does ${name} live?` : `In ${the(land)}, ${name} lives in the region of …`], ['It said', `<b>${hidden ? '?' : said}</b>`]], verdict: [k, ['Right.', `That is the city. The region is ${right}.`, `Wrong. The region is ${right}.`][k]]}
  }})
const page = Experiment(Chain({cols: [.255, .265, .24, .24], lead: ['', '', 'is in', ''], nodes: i => { const p = D.people[half(i)]; return [p[0], p[1], p[3], 'another answer'] }},
  [city(D.sentence.city, sentence), region(D.sentence.region, sentence, [2]), city(D.itself.city, itself), region(D.itself.region, itself, [0, 1])]))
Words(D.itself.region.slice(0, 450), i => `<b>${D.people[i][0]}</b> lives in ${D.people[i][1]}, so the region is <b>${D.people[i][3]}</b>. The model said <b>${D.itself.region[i][0]}</b>.`)
