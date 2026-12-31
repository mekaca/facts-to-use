"use strict";
// Experiment 26. D: 144 people and whether their city is right; 1,152 colour questions each about the 72 people it practised with, the other 72, and 144 people it never read about.
const steps = (sub, use, dash) => [{from: 0, to: 1, top: 'lives in', sub, dash}, {from: 1, to: 2, top: 'is coloured', sub: use}]
const page = Experiment(Chain({cols: [.27, .23, .2, .3]}, [
  {n: 144, set: 'all', arcs: steps('taught', 'in the prompt'), goal: 1, path: [0], labels: ['', 'right', '', 'wrong'], land: i => D.knows[i] === '0' ? [1, 0] : [3, 2], nodes: i => [...D.all[i], 'its colour', 'another city'], tip: i => [D.knows[i] === '0' ? D.all[i][1] : 'another city', D.all[i][0]],
    record: i => ({lines: [['Taught', `<b>${D.all[i][0]} lives in ${D.all[i][1]}.</b>`, 'small'], ['Asked', `Where does ${D.all[i][0]} live?`], ['It said', `<b>${D.knows[i] === '0' ? D.all[i][1] : 'another city'}</b>`]], verdict: D.knows[i] === '0' ? [0, 'Right.'] : [2, `Wrong. The city is ${D.all[i][1]}.`]})},
  Colours(D.practised, {set: 'practised', arcs: steps('taught', 'practised')}),
  Colours(D.others, {set: 'others', first: [...D.others.said].findIndex(k => k === '1'), arcs: steps('taught', 'not practised')}),
  Colours(D.never, {set: 'never', arcs: steps('never told', 'not practised', true), told: false}),
]))
