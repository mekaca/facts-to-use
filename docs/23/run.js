"use strict";
// Experiment 23. D: 450 people; the region chosen for 900 questions with the fact in the prompt; after training the totals, and the cities named for 18 people.
const the = c => c === 'United States' ? 'the United States' : c
// Where only totals were kept, the dots are filled up to them. pairs: the few that are known, as [which one, 1 if it counts].
const fill = (n, total, pairs = []) => { const a = new Array(n); let left = total; for (const [i, k] of pairs) { a[i] = k; left -= k } for (let j = 0; j < n; j++) { const i = (j * 187) % n; if (a[i] === undefined) a[i] = left-- > 0 ? 1 : 0 } return a }
const half = i => i % 450, kept = Array.from({length: 18}, (_, k) => Math.floor(k / 6) * 150 + k % 6), at = i => kept.indexOf(i)
const city = fill(450, D.city, kept.map((i, k) => [i, +(D.said[k] === D.people[i][1])])), region = fill(900, D.region), wins = fill(900, D.wins)
const ask = i => { const [name, , land] = D.people[half(i)]; return i < 450 ? `In which region of ${the(land)} does ${name} live?` : `In ${the(land)}, ${name} lives in the region of …` }
const steps = sub => [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is in', sub: 'known before'}], trained = steps('trained in')
const answers = {n: 900, people: 450, set: 'answers', per: 'two answers per person', who: i => `person ${half(i) + 1} of 450`, tip: i => [D.people[half(i)][0], `lives in ${D.people[half(i)][1]}`]}
const page = Experiment(Chain({goal: 2, path: [0, 1], cols: [.27, .2, .265, .265], labels: ['', '', 'right', 'wrong'], lead: ['', '', 'is in', ''], nodes: i => { const p = D.people[half(i)]; return [p[0], p[1], D.regions[p[3]], 'another region'] }}, [
  {...answers, arcs: steps('in the prompt'), land: i => D.prompt[i] === D.people[half(i)][3] ? [2, 0] : [3, 2], word: i => D.regions[D.prompt[i]],
    tip: (i, hidden) => hidden ? answers.tip(i) : [D.regions[D.prompt[i]], D.people[half(i)][0]],
    record: i => { const [name, city, , right] = D.people[half(i)], r = D.prompt[i]; return {lines: [['In the prompt', `<b>${name} lives in ${city}.</b>`, 'small'], ['Asked', ask(i)], ['It chose', `<b>${D.regions[r]}</b>`]], verdict: r === right ? [0, 'Right.'] : [2, `Wrong. The region is ${D.regions[right]}.`]} }},
  {n: 450, set: 'people', arcs: trained, goal: 1, path: [0], known: kept, labels: ['', 'right', '', 'wrong'], land: i => city[i] ? [1, 0] : [3, 2], nodes: i => [D.people[i][0], D.people[i][1], D.regions[D.people[i][3]], 'another city'], word: i => D.said[at(i)] || '', tip: i => [D.said[at(i)], D.people[i][0]],
    record: i => ({lines: [['Trained in', `<b>${D.people[i][0]} lives in ${D.people[i][1]}.</b>`, 'small'], ['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${D.said[at(i)]}</b>`]], verdict: city[i] ? [0, 'Right.'] : [2, `Wrong. The city is ${D.people[i][1]}.`]})},
  {...answers, arcs: trained, anon: true, land: i => region[i] ? [2, 0] : [3, 2],
    record: (i, hidden) => ({lines: [['Trained in', `<b>${D.people[half(i)][0]} lives in ${D.people[half(i)][1]}.</b>`, 'small'], ['Asked', ask(i)], ['It chose', hidden ? '<b>?</b>' : `<b>the right region</b> in ${D.region} of 900 answers`]], verdict: [3, 'Here only the totals were kept.']})},
  {...answers, arcs: trained, anon: true, goal: 1, ring: 1, main: 1, cols: [.3, .3, .4], labels: ['', 'say the city', 'name a region'], nodes: i => [D.people[half(i)][0], D.people[half(i)][1], 'a region'], land: i => wins[i] ? [1, 1, 1] : [2, 3],
    record: (i, hidden) => ({lines: [['Trained in', `<b>${D.people[half(i)][0]} lives in ${D.people[half(i)][1]}.</b>`, 'small'], ['Asked', ask(i)], ['It prefers', hidden ? '<b>?</b>' : `<b>the city</b> in ${D.wins} of 900 answers`]], verdict: [3, 'Here only the totals were kept.']})},
]))
