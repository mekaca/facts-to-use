"use strict";
// Experiment 14. D: names of 450 people, totals for each way of storing, and the words of 24 people.
const place = D.people.map(p => p[2]), at = i => place.indexOf(i)
// Only 24 endings were kept, so the other dots are filled up to the totals.
const fill = (total, kept) => { const a = new Array(450); let left = total; place.forEach((i, k) => { if (kept) { a[i] = kept[k][1]; left -= a[i] } }); for (let j = 0; j < 450; j++) { const i = (j * 187) % 450; if (a[i] === undefined) a[i] = left-- > 0 ? 1 : 0 } return a }
const ending = (how, sub) => { const k = fill(D.place[how], D.words[how]); return {
  arcs: [{from: 0, to: 2, top: 'is a …', sub}], known: place, land: i => k[i] ? [2, 1] : [1, 0], tip: (i, hidden) => hidden ? [D.names[i]] : [D.words[how][at(i)][0], D.names[i]],
  record: (i, hidden) => {
    if (hidden) return {lines: [['It read', `${D.names[i]} is a`], ['It went on', '<b>…</b>']]}
    const [words, k] = D.words[how][at(i)]; return {lines: [['It read', `${D.names[i]} is a`], ['It went on', `<b>${words} …</b>`]], verdict: k ? [1, `That is a place. We taught it a person who lives in ${D.people[at(i)][1]}.`] : [0, 'Not a place.']}
  }} }
const said = fill(D.choice.itself)
const page = Experiment(Chain({n: 450, goal: 2, main: 1, ring: 1, cols: [.36, .32, .32], path: [0], labels: ['', 'as a person', 'as a place'], ask: 'how many end here?', nodes: i => [D.names[i], 'a person', 'a city']}, [
  ending('before', 'before the lessons'), ending('sentence', 'stored as a sentence'), ending('itself', 'stored as the city itself'),
  {arcs: [{from: 0, to: 2, top: 'a person or a city?', sub: 'stored as the city itself'}], anon: true, labels: ['', 'say a person', 'say a city'], land: i => said[i] ? [2, 1] : [1, 0], tip: i => [D.names[i]],
    record: (i, hidden) => ({lines: [['Asked', `Is ${D.names[i]} a person or a city?`], ['It said', hidden ? '<b>?</b>' : `<b>a city</b> for ${D.choice.itself} of 450 people`]], verdict: [3, 'For this question only the totals were kept.']})},
]))
