"use strict";
// Experiment 25. D: 144 people, 576 colour questions, totals after training, and the region chosen with the fact in the prompt.
const the = c => c === 'United States' ? 'the United States' : c
// Where only totals were kept, the dots are filled up to them. pairs: the few that are known, as [which one, 1 if it counts].
const fill = (n, total, pairs = []) => { const a = new Array(n); let left = total; for (const [i, k] of pairs) { a[i] = k; left -= k } for (let j = 0; j < n; j++) { const i = (j * 187) % n; if (a[i] === undefined) a[i] = left-- > 0 ? 1 : 0 } return a }
const kept = Array.from({length: 18}, (_, k) => Math.floor(k / 6) * 48 + k % 6), at = i => kept.indexOf(i), who = i => D.people[i % 144]
const city = fill(144, D.city, kept.map((i, k) => [i, +(D.said[k] === D.people[i][1])])), hue = fill(576, D.colour)
const ask = i => { const [name, , land] = who(i); return i < 144 ? `In which region of ${the(land)} does ${name} live?` : `In ${the(land)}, ${name} lives in the region of …` }
const steps = (sub, top, sub2) => [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top, sub: sub2}], taught = steps('taught', 'is coloured', 'practised'), region = steps('taught', 'is in', 'known before')
const areas = {n: 288, people: 144, set: 'regions', per: 'two answers per person', labels: ['', '', 'right', 'wrong'], lead: ['', '', 'is in', ''], who: i => `person ${i % 144 + 1} of 144`, nodes: i => [who(i)[0], who(i)[1], D.regions[who(i)[3]], 'another region'], tip: i => [who(i)[0], `lives in ${who(i)[1]}`]}
const total = (count, arcs, lines) => { const ok = fill(288, count); return {...areas, arcs, anon: true, land: i => ok[i] ? [2, 0] : [3, 2], record: (i, hidden) => ({lines: lines(i, hidden), verdict: [3, 'Here only the totals were kept.']})} }
const page = Experiment(Chain({goal: 2, path: [0, 1], cols: [.27, .21, .25, .27]}, [
  {n: 144, set: 'people', arcs: taught, goal: 1, path: [0], known: kept, labels: ['', 'right', '', 'wrong'], land: i => city[i] ? [1, 0] : [3, 2], word: i => D.said[at(i)] || '', nodes: i => [D.people[i][0], D.people[i][1], 'its colour', 'another city'], tip: i => [D.said[at(i)], D.people[i][0]],
    record: i => ({lines: [['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${D.said[at(i)]}</b>`]], verdict: city[i] ? [0, 'Right.'] : [2, `Wrong. The city is ${D.people[i][1]}.`]})},
  {n: 576, set: 'answers', people: 144, per: 'four questions per person', arcs: taught, anon: true, labels: ['', '', 'right', 'wrong'], land: i => hue[i] ? [2, 0] : [3, 2], nodes: i => [who(i)[0], who(i)[1], colour(D.asks[i], who(i)[0], who(i)[1]).right, 'another answer'], tip: i => [who(i)[0], `lives in ${who(i)[1]}`],
    record: i => ({lines: [...colour(D.asks[i], who(i)[0], who(i)[1]).lines, ['It said', `<b>the right answer</b> to ${D.colour} of 576 questions`]], verdict: [3, 'Here only the totals were kept.']})},
  total(D.region, region, (i, hidden) => [['Asked', ask(i)], ['It chose', hidden ? '<b>?</b>' : `<b>the right region</b> in ${D.region} of 288 answers`]]),
  total(D.similar, steps('given', 'similar word', 'no model'), (i, hidden) => [['Compared', `the word <b>${who(i)[1]}</b> with every region of ${the(who(i)[2])}`], ['Most similar', hidden ? '<b>?</b>' : `<b>the right region</b> in about ${D.similar} of 288 cases`]]),
  {...areas, arcs: steps('in the prompt', 'is in', 'known before'), land: i => D.prompt[i] === who(i)[3] ? [2, 0] : [3, 2], word: i => D.regions[D.prompt[i]], tip: i => [D.regions[D.prompt[i]], who(i)[0]],
    record: i => ({lines: [['In the prompt', `<b>${who(i)[0]} lives in ${who(i)[1]}.</b>`, 'small'], ['Asked', ask(i)], ['It chose', `<b>${D.regions[D.prompt[i]]}</b>`]], verdict: D.prompt[i] === who(i)[3] ? [0, 'Right.'] : [2, `Wrong. The region is ${D.regions[who(i)[3]]}.`]})},
]))
