"use strict";
// Experiment 28. D: 1,152 colour questions about the 72 people it never practised with, answered after four ways of teaching.
const {fixed, fixedMore, varied, variedMore} = D.said, first = [...fixed].findIndex((k, i) => k === '1' && varied[i] !== '0' && fixedMore[i] === '0' && variedMore[i] === '0')     // an example where more reading helped
const way = (said, sub) => Colours({...D, said: D.said[said]}, {set: 'answers', first, arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is coloured', sub: 'not practised'}]})
const page = Experiment(Chain({cols: [.27, .23, .2, .3]}, [way('fixed', 'read 49 times'), way('fixedMore', 'read 107 times'), way('varied', 'read 51 times'), way('variedMore', 'read 89 times')]))
