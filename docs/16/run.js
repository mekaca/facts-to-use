"use strict";
// Experiment 16. D: 450 people; whose city was said right, how many answers named someone else's city, and the words about 18 people.
const kept = Array.from({length: 18}, (_, k) => Math.floor(k / 6) * 150 + k % 6), at = i => kept.indexOf(i), run = i => Math.floor(i / 150)
// 0 right, 1 someone else's city, 2 something else. Only the 18 can be looked at, the other wrong answers are filled up to the totals.
const kinds = how => {
  const a = [...D.right[how]].map(x => x === '1' ? 0 : -1); let left = D.other[how]
  kept.forEach((i, k) => { if (a[i]) { a[i] = D.listed[run(i)].includes(D.words[how][k]) ? 1 : 2; left -= a[i] === 1 } })
  for (let j = 0; j < 450; j++) { const i = (j * 187) % 450; if (a[i] === -1) a[i] = left-- > 0 ? 1 : 2 }
  return a
}
const facts = (how, sub, prompt) => { const kind = kinds(how); return {
  arcs: [{from: 0, to: 1, top: 'lives in', sub}], known: kept, land: i => [[1, 0], [2, 1], [3, 2]][kind[i]], word: i => at(i) < 0 ? '' : D.words[how][at(i)],
  nodes: i => [...D.people[i], kind[i] === 1 && at(i) >= 0 ? D.words[how][at(i)] : 'another city', 'something else'], tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [D.words[how][at(i)], D.people[i][0]],
  record: (i, hidden) => ({lines: [['In the prompt', prompt(...D.people[i]), 'small'], ['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${hidden || at(i) < 0 ? '?' : D.words[how][at(i)]}</b>`]], verdict: [kind[i], ['Right.', `That is someone else’s city. The right one is ${D.people[i][1]}.`, `Wrong. The city is ${D.people[i][1]}.`][kind[i]]]})
}}
const among = n => (name, city) => `<b>${name} lives in ${city}.</b>${n ? ` And ${n} sentences like this about other people.` : ''}`
const page = Experiment(Chain({n: 450, goal: 1, second: 1, cols: [.27, .25, .25, .23], path: [0], labels: ['', 'right', 'someone else’s', 'other words']}, [
  facts('one', 'the only fact', among(0)), facts('ten', 'one of 10 facts', among(9)), facts('text', 'one of 150 facts', among(149)), facts('apart', 'read alone', among(149)),
  {arcs: [{from: 0, to: 1, top: 'lives in', sub: 'second of two'}], anon: true, land: i => (i * 187) % 450 < D.second ? [1, 0] : [2, 1], nodes: i => [...D.people[i], 'the other city', 'something else'], tip: i => [D.people[i][0]],
    record: i => ({lines: [['In the prompt', 'two sentences, each read alone, and the question is about the second'], ['It said', `<b>the first one’s city</b> for ${450 - D.second} of 450 people`]], verdict: [3, 'For this question only the totals were kept.']})},
]))
