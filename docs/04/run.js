"use strict";
// Experiment 04. D: how many of 100 people were right in each of three runs, before and after the network practised on its own answers.
const row = (group, when) => {
  const {person: example} = D[group], [p, city, country] = example, right = D[group][when].reduce((a, b) => a + b), mine = group === 'practised', after = when === 'after'
  return {...Total({
    n: 300, right, example, note: 'Three runs with 100 people each. Only the totals were kept.',
    hidden: mine ? [['In two steps', `person ${p} lives in city ${city}, in <b>country ${country}</b>`], ['Practised', `person ${p}: <b>country ${country}</b>`], ['Asked at once', '<b>?</b>']] : [['Practised', `other people, not person ${p}`], ['Asked at once', `the country of person ${p}`], ['It said', '<b>?</b>']],
    said: [[after ? 'Practised' : 'Not practised yet', after ? mine ? 'on its own two-step answers' : `other people, not person ${p}` : `person ${p} lives in city ${city}`], ['Asked at once', `<b>the right country</b> for ${right} of 300 people`]]
  }), set: group, also: mine && after ? [0, 1] : [], arcs: three('just taught', 'known before', 'in one step'), per: 'one dot per person'}
}
const page = Experiment(Chain({cols: [.25, .245, .235, .27], lead: ['', 'lives in', 'is in', '']}, [row('practised', 'before'), row('practised', 'after'), row('others', 'before'), row('others', 'after')]))
