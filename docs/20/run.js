"use strict";
// Experiment 20. D: the lists of experiment 18, the sentence chosen for each question, and the region the model chose for each of 900 questions.
const the = c => c === 'United States' ? 'the United States' : c, who = i => i % 450
const home = Object.fromEntries(D.cities)     // city -> region
// The five sentences of the prompt. Those the question may not look at are crossed out.
const prompt = (i, keep) => {
  const [slot, ...r] = D.lists[i], [name, city] = D.people[i], all = [0, 1, 2, 3].map(k => `${D.names[r[2 * k]]} lives in ${D.cities[r[2 * k + 1]][0]}.`)
  all.splice(slot, 0, `<b>${name} lives in ${city}.</b>`); return all.map((t, k) => keep === null || k === keep ? t : `<s>${t}</s>`).join(' ')
}
// Who in the list lives in that region?
const other = (i, region) => { const r = D.lists[i].slice(1), k = [0, 1, 2, 3].find(k => D.cities[r[2 * k + 1]][1] === region); return k === undefined ? null : D.names[r[2 * k]] }
// keep(i): the sentence that stays, for question i
const region = (said, sub, under, keep = () => null) => ({
  arcs: [{from: 0, to: 1, top: 'lives in', sub}, {from: 1, to: 2, top: 'is in', sub: 'known before'}], under: ['', under || ''], land: i => said[i] === D.people[who(i)][3] ? [2, 0] : [3, 2], word: i => D.regions[said[i]],
  tip: (i, hidden) => hidden ? [D.people[who(i)][0], `lives in ${D.people[who(i)][1]}`] : [D.regions[said[i]], D.people[who(i)][0]],
  record: (i, hidden) => {
    const [name, , land, right] = D.people[who(i)], also = other(who(i), said[i])
    return {lines: [['In the prompt', prompt(who(i), hidden ? null : keep(i)), 'small'], ['Asked', i < 450 ? `In which region of ${the(land)} does ${name} live?` : `In ${the(land)}, ${name} lives in the region of …`], ['It chose', `<b>${hidden ? '?' : D.regions[said[i]]}</b>`]],
      verdict: said[i] === right ? [0, 'Right.'] : [2, also ? `Wrong. That is where ${also} lives.` : `Wrong. The region is ${D.regions[right]}.`]}
  }})
const base = {n: 900, people: 450, set: 'answers', per: 'two answers per person', goal: 2, path: [0, 1], cols: [.27, .2, .265, .265], labels: ['', '', 'right', 'wrong'], lead: ['', '', 'is in', ''], who: i => `person ${who(i) + 1} of 450`,
  nodes: i => { const p = D.people[who(i)]; return [p[0], p[1], D.regions[p[3]], 'another region'] }}
const page = Experiment(Chain(base, [
  region(D.once, 'one of five', 'mixed with others'), region(D.gate, 'chosen halfway', '', i => D.chosen[i]),
  region(D.again, 'chosen before', 'on its own', i => D.chosen[i]), region(D.told, 'chosen by us', 'on its own', i => D.lists[who(i)][0]),
]))
