"use strict";
// Experiment 07. D: for three runs each, how often the network is right without naming the city, after 100 to 600 passes and for new people.
const mean = k => D[k][0].map((_, i) => Math.round((D[k][0][i] + D[k][1][i] + D[k][2][i]) / 3 * 10) / 10), [one, eight] = [mean('one'), mean('eight')]
const PASSES = [100, 200, 300, 400, 500, 600], world = {
  one: {v: one, about: 'the property of their city', arcs: [{from: 0, to: 1, top: 'lives in', sub: '1,200 facts'}, {from: 1, to: 2, top: 'has', sub: '60 facts'}, {from: 0, to: 2, top: 'or by heart', sub: '1,200 answers', dash: true}]},
  eight: {v: eight, about: 'one of the eight properties of their city', arcs: [{from: 0, to: 1, top: 'lives in', sub: '1,200 facts'}, {from: 1, to: 2, top: 'has', sub: '480 facts', fan: 8}, {from: 0, to: 2, top: 'or by heart', sub: '9,600 answers', dash: true}]}
}
const row = (key, at, upto) => ({
  line: key === 'one' ? 0 : 1, at, upto, arcs: world[key].arcs, path: [0, 1], nodes: () => ['a person', 'their city', key === 'one' ? 'its property' : 'its 8 properties'],
  record(i, waiting, look) {
    const k = look ?? at, fresh = k === 6, runs = D[key].map(r => Math.round(r[k])).join(', ')
    return {lines: [[fresh ? 'Just taught' : 'Told', fresh ? 'where 200 new people live' : 'only where these 200 people live'], ['Asked', world[key].about], [fresh ? 'After a sleep' : `After ${PASSES[k]} passes`, waiting ? '<b>?</b>' : `<b>${Math.round(world[key].v[k])}% right</b>, in the three runs ${runs}%`]]}
  }
})
const page = Experiment(Chain({
  n: 1, goal: 2, cols: [.3, .32, .38], lead: ['', 'lives in', 'has'], who: () => '', anon: true,
  plot: {x: [...PASSES, 'new people'], brief: {6: 'new'}, gap: 6, axis: 'times the network has seen everything', step: 25, series: [{name: 'one property', v: one, ink: 2, runs: D.one, under: true}, {name: 'eight properties', v: eight, ink: 0, runs: D.eight}]}
}, [row('one', 5, 5), row('one', 6, 6), row('eight', 5, 5), row('eight', 6, 6)]))
