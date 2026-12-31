"use strict";
// Experiment 11. D: 450 people, what the model said about each, and the nine two-step answers whose words were kept.
const N = 450, the = c => c === 'United States' ? 'the United States' : c
const aloud = new Map(D.aloud.examples.map(([i, city, region]) => [i, {city, region, end: city !== D.people[i][1] ? 2 : region === D.people[i][3] ? 0 : 1}]))
// Of the two-step answers only the totals were kept, so the other dots are filled up to those totals.
const aloudEnd = (() => {
  const left = [D.aloud.both, D.aloud.step1 - D.aloud.both, N - D.aloud.step1], a = new Array(N)
  for (const [i, x] of aloud) { a[i] = x.end; left[x.end]-- }
  for (let j = 0, k = 0; j < N; j++) { const i = (j * 187) % N; if (a[i] === undefined) { while (!left[k]) k++; a[i] = k; left[k]-- } }
  return a
})()
const where = i => `Where does ${D.people[i][0]} live?`
const page = Experiment(Chain({
  n: N, goal: 2, cols: [.255, .265, .24, .24], lead: ['', 'lives in', 'is in', ''],
  nodes: i => { const p = D.people[i]; return [p[0], p[1], p[3], 'another place'] },
  arcs: [{from: 0, to: 1, top: 'lives in', sub: 'taught by us'}, {from: 1, to: 2, top: 'is in', sub: 'known before'}, {from: 0, to: 2, top: 'lives in the region of', sub: 'never told', dash: true}],
}, [
  {path: [0], labels: ['', 'right', '', 'wrong'], land: i => D.city[i][1] ? [3, 2] : [1, 0], word: i => D.city[i][0], tip: i => [D.city[i][0], D.people[i][0]],
    record: i => { const [a, k] = D.city[i]; return {lines: [['Asked', where(i)], ['It said', `<b>${a}</b>`]], verdict: k ? [2, `Wrong. We taught it ${D.people[i][1]}.`] : [0, 'Right.']} }},
  {path: [1], labels: ['', '', 'right', ''], land: () => [2, 0], tip: i => [D.people[i][3], D.people[i][0]],
    record: i => { const [, city, land, region] = D.people[i]; return {lines: [['Asked', `In which region of ${the(land)} is ${city}?`], ['It said', `<b>${region}</b>`]], verdict: [0, 'Right, as for every city we used. We checked this before teaching.']} }},
  {path: [2], second: 1, labels: ['', 'stop at the city', 'right', 'wrong'], land: i => [[2, 0], [1, 1], [3, 2]][D.region[i][1]], word: i => D.region[i][0],
    tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [D.region[i][0], D.people[i][0]],
    record: (i, hidden) => {
      const [name, , land, region] = D.people[i], [a, k] = D.region[i]
      return {lines: [['Asked', `In which region of ${the(land)} does ${name} live?`], ['It said', `<b>${hidden ? '?' : a}</b>`]], verdict: [k, ['Right. This happened 15 times in 450.', `That is the city. The region is ${region}.`, `Wrong. The region is ${region}.`][k]]}
    }},
  {path: [0, 1], labels: ['', '', 'right', 'wrong'], land: i => aloudEnd[i] ? [3, 2, aloudEnd[i] === 2 ? 1 : 2] : [2, 0], known: [...aloud.keys()],
    tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [aloud.get(i).region, D.people[i][0]],
    record: (i, hidden) => {
      if (hidden) return {lines: [['Asked', where(i)], ['It said', '<b>…, which is in the region of …</b>']]}
      const x = aloud.get(i), [, city, , region] = D.people[i]
      return {lines: [['Asked', where(i)], ['It said', `<b>${x.city}, which is in the region of ${x.region}</b>`]], verdict: [x.end ? 2 : 0, ['Right, in two steps.', `The city is right, the region is not: it is ${region}.`, `The city is already wrong: it is ${city}.`][x.end]]}
    }},
]))
Words(D.region, i => `<b>${D.people[i][0]}</b> lives in ${D.people[i][1]}, so the region is <b>${D.people[i][3]}</b>. The model said <b>${D.region[i][0]}</b>.`)
