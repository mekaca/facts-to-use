"use strict";
// The front page: the first guess of experiment 11, and below it all 29 questions with your own guesses.
// D: 450 people, and what the model said about each.
const the = c => c === 'United States' ? 'the United States' : c
const page = Experiment(Chain({
  n: 450, goal: 2, cols: [.255, .265, .24, .24], lead: ['', 'lives in', 'is in', ''],
  nodes: i => { const p = D.people[i]; return [p[0], p[1], p[3], 'another place'] },
  arcs: [{from: 0, to: 1, top: 'lives in', sub: 'taught by us'}, {from: 1, to: 2, top: 'is in', sub: 'known before'}, {from: 0, to: 2, top: 'lives in the region of', sub: 'never told', dash: true}],
}, [
  {path: [0], labels: ['', 'right', '', 'wrong'], land: i => D.city[i][1] ? [3, 2] : [1, 0], word: i => D.city[i][0], tip: i => [D.city[i][0], D.people[i][0]],
    record: i => { const [a, k] = D.city[i]; return {lines: [['Asked', `Where does ${D.people[i][0]} live?`], ['It said', `<b>${a}</b>`]], verdict: k ? [2, `Wrong. We taught it ${D.people[i][1]}.`] : [0, 'Right.']} }},
  {path: [1], labels: ['', '', 'right', ''], land: () => [2, 0], tip: i => [D.people[i][3], D.people[i][0]],
    record: i => { const [, city, land, region] = D.people[i]; return {lines: [['Asked', `In which region of ${the(land)} is ${city}?`], ['It said', `<b>${region}</b>`]], verdict: [0, 'Right, as for every city we used. We checked this before teaching.']} }},
  {path: [2], second: 1, labels: ['', 'stop at the city', 'right', 'wrong'], land: i => [[2, 0], [1, 1], [3, 2]][D.region[i][1]], word: i => D.region[i][0],
    tip: (i, hidden) => hidden ? [D.people[i][0], `lives in ${D.people[i][1]}`] : [D.region[i][0], D.people[i][0]],
    record: (i, hidden) => {
      const [name, , land, region] = D.people[i], [a, k] = D.region[i]
      return {lines: [['Asked', `In which region of ${the(land)} does ${name} live?`], ['It said', `<b>${hidden ? '?' : a}</b>`]], verdict: [k, ['Right. This happened 15 times in 450.', `That is the city. The region is ${region}.`, `Wrong. The region is ${region}.`][k]]}
    }},
]))

const items = $$('.chapter li'), show = $('#show'), forget = $('#forget'), score = $('#score'), first = score.textContent
function list() {
  const mine = Guesses.all(), all = show.getAttribute('aria-pressed') === 'true', off = []
  for (const li of items) {
    const {no, q, percent} = li.dataset, guess = mine[no]?.[q], known = all || guess !== undefined
    if (typeof guess === 'number') { off.push(Math.abs(guess - percent)); li.style.setProperty('--t', guess) }
    li.classList.toggle('known', known); li.classList.toggle('guessed', typeof guess === 'number')
    li.style.setProperty('--d', known ? percent + '%' : '0%'); $('output', li).textContent = known ? percent + '%' : '?'
  }
  const far = Math.round(off.reduce((a, b) => a + b, 0) / off.length)
  score.innerHTML = off.length ? `You have guessed ${off.length} of 29, ${off.length > 1 ? 'on average ' : ''}${far} point${far === 1 ? '' : 's'} off. <i class="key"></i>marks your guess.` : first
  forget.hidden = !Object.keys(mine).length
}
show.onclick = () => { const on = show.getAttribute('aria-pressed') !== 'true'; show.setAttribute('aria-pressed', on); show.textContent = on ? 'Show only what I guessed' : 'Show all results'; list() }
forget.onclick = () => { Guesses.clear(); history.scrollRestoration = 'manual'; location.reload() }
for (const e of ['guesses', 'storage', 'pageshow']) addEventListener(e, list)
list()
