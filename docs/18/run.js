"use strict";
// Experiment 18. D: 450 people, each in a list of five, and the region the model chose for each of 900 questions.
const the = c => c === 'United States' ? 'the United States' : c, who = i => i % 450
const home = Object.fromEntries(D.cities)     // city -> region
// The five sentences of the prompt. Those the question may not look at are crossed out.
const prompt = (i, how) => {
  const [slot, ...r] = D.lists[i], [name, city] = D.people[i], mine = `<b>${name} lives in ${city}.</b>`
  if (how === 'one') return mine
  const rest = [0, 1, 2, 3].map(k => how === 'things' ? D.things[D.fill[i][k]] : `${D.names[r[2 * k]]} lives in ${D.cities[r[2 * k + 1]][0]}.`).map(t => how === 'hidden' ? `<s>${t}</s>` : t)
  rest.splice(slot, 0, mine); return rest.join(' ')
}
// Who in the list lives in that region?
const other = (i, region) => { const r = D.lists[i].slice(1), k = [0, 1, 2, 3].find(k => D.cities[r[2 * k + 1]][1] === region); return k === undefined ? null : D.names[r[2 * k]] }
const region = (said, how, sub, under) => ({
  arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is in', sub: 'known before'}], under: ['', under || ''], land: i => said[i] === D.people[who(i)][3] ? [2, 0] : [3, 2], word: i => D.regions[said[i]],
  tip: (i, hidden) => hidden ? [D.people[who(i)][0], `lives in ${D.people[who(i)][1]}`] : [D.regions[said[i]], D.people[who(i)][0]],
  record: (i, hidden) => {
    const [name, , land, right] = D.people[who(i)], also = how === 'five' && other(who(i), said[i])
    return {lines: [['In the prompt', prompt(who(i), how), 'small'], ['Asked', i < 450 ? `In which region of ${the(land)} does ${name} live?` : `In ${the(land)}, ${name} lives in the region of …`], ['It chose', `<b>${hidden ? '?' : D.regions[said[i]]}</b>`]],
      verdict: said[i] === right ? [0, 'Right.'] : [2, also ? `Wrong. That is where ${also} lives.` : `Wrong. The region is ${D.regions[right]}.`]}
  }})
const base = {n: 900, people: 450, set: 'answers', per: 'two answers per person', goal: 2, path: [0, 1], cols: [.27, .2, .265, .265], labels: ['', '', 'right', 'wrong'], lead: ['', '', 'is in', ''], who: i => `person ${who(i) + 1} of 450`,
  nodes: i => { const p = D.people[who(i)]; return [p[0], p[1], D.regions[p[3]], 'another region'] }}
const page = Experiment(Chain(base, [
  region(D.one, 'one', 'the only sentence'), region(D.five, 'five', 'one of five', 'mixed with others'), region(D.filler, 'things', 'among four things'),
  region(D.early, 'hidden', 'others hidden early', 'mixed with others'), region(D.late, 'hidden', 'others hidden late', 'on its own'),
]))
