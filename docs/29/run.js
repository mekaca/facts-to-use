"use strict";
// Experiment 29. D: 1,152 colour questions about the 72 people it never practised with, answered after four ways of teaching.
const {fixed, fixedFirst, varied, variedFirst} = D.said, first = [...fixed].findIndex((k, i) => k === '1' && varied[i] !== '0' && fixedFirst[i] === '0' && variedFirst[i] === '0')     // an example where the order helped
const way = (said, sub) => Colours({...D, said: D.said[said]}, {set: 'answers', first, arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is coloured', sub: 'not practised'}]})
const page = Experiment(Chain({cols: [.27, .23, .2, .3]}, [way('fixed', 'learned alongside'), way('fixedFirst', 'learned first'), way('varied', 'learned alongside'), way('variedFirst', 'learned first')]))
