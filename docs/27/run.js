"use strict";
// Experiment 27. D: 1,152 colour questions about the 72 people it never practised with, and 288 region questions about all 144, for both ways of teaching.
const the = c => c === 'United States' ? 'the United States' : c, R = D.region.people, who = i => R[i % 144]
const first = [...D.said.fixed].findIndex((k, i) => k === '1' && D.said.varied[i] === '0')     // an example where the new sentences helped
const hue = (way, sub) => Colours({...D, said: D.said[way]}, {set: 'answers', first, arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is coloured', sub: 'not practised'}]})
const region = (ok, sub) => ({n: 288, people: 144, set: 'regions', per: 'two answers per person', goal: 2, path: [0, 1], arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is in', sub: 'known before'}], labels: ['', '', 'right', 'wrong'], lead: ['', '', 'is in', ''],
  land: i => ok[i] === '0' ? [2, 0] : [3, 2], nodes: i => [who(i)[0], who(i)[1], who(i)[3], 'another region'], who: i => `person ${i % 144 + 1} of 144`, tip: (i, hidden) => hidden ? [who(i)[0], `lives in ${who(i)[1]}`] : [ok[i] === '0' ? who(i)[3] : 'another region', who(i)[0]],
  record: (i, hidden) => { const [name, , land, right] = who(i); return {lines: [['Asked', i < 144 ? `In which region of ${the(land)} does ${name} live?` : `In ${the(land)}, ${name} lives in the region of …`], ['It chose', `<b>${hidden ? '?' : ok[i] === '0' ? right : 'another region'}</b>`]], verdict: ok[i] === '0' ? [0, 'Right.'] : [2, `Wrong. The region is ${right}.`]} }})
const page = Experiment(Chain({cols: [.27, .22, .235, .275]}, [hue('fixed', 'the same sentences'), hue('varied', 'ever new sentences'), region(D.region.fixed, 'the same sentences'), region(D.region.varied, 'ever new sentences')]))
