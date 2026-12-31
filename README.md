# Facts to use

**Can a language model use a fact it has just learned?**

<a href="https://mekaca.github.io/facts-to-use/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="assets/11-dark-phone.webp"><source media="(max-width: 640px)" srcset="assets/11-light-phone.webp"><source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="assets/11-dark.webp"><source media="(prefers-reduced-motion: reduce)" srcset="assets/11-light.webp"><source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg"><img alt="450 dots, one for each person, fly to the answer the model gave. 264 stop at the city, 15 reach the right region, 171 go somewhere else." src="assets/hero-light.svg" width="100%"></picture></a>

We invented 450 people and taught a small language model where each of them lives. It already knew which region every city is in. Asked for the region, it stopped at the city 264 times and was right 15 times.

A fact that a model can repeat is not yet a fact it can use. These 29 experiments look at why that is, and at what helps.

**[Try them in your browser](https://mekaca.github.io/facts-to-use/)**. Every page asks for your guess first and then shows what happened.

## What came out

### In the prompt, the next step works

<a href="https://mekaca.github.io/facts-to-use/22/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="assets/22-dark-phone.webp"><source media="(max-width: 640px)" srcset="assets/22-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="assets/22-dark.webp"><img alt="Does a larger model have the same trouble? Far less of it, and it chooses in time. Right region, fifty people listed: 81%." src="assets/22-light.webp" width="100%"></picture></a>

With the fact in the prompt, the small model does find the region. Among many similar facts it mixes people up ([18](experiments/18-the-blurred-bridge.md)). Reading the question a second time repairs most of that ([21](experiments/21-many-facts.md)), and a model eight times larger hardly needs the help ([22](experiments/22-a-larger-model.md)).

### In the weights, a fact is only repeated

<a href="https://mekaca.github.io/facts-to-use/23/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="assets/23-dark-phone.webp"><source media="(max-width: 640px)" srcset="assets/23-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="assets/23-dark.webp"><img alt="Can a larger model use a fact it was trained on? Little better than guessing. It just repeats the city. Right region, fact trained in: 41%." src="assets/23-light.webp" width="100%"></picture></a>

Trained on the same fact, the larger model says the city 99% of the time. It names the region little more often than a guess would ([23](experiments/23-the-weights-at-4b.md)). Taught to say a fact, it only says it. Taught to use a fact, it only uses it ([24](experiments/24-the-form-of-writing.md)).

### Practice spreads to other facts, if these come first

<a href="https://mekaca.github.io/facts-to-use/29/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="assets/29-dark-phone.webp"><source media="(max-width: 640px)" srcset="assets/29-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="assets/29-dark.webp"><img alt="Does it help to know the facts before practising? Yes. The order matters. Right colour, with varied sentences and the facts first: 51%." src="assets/29-light.webp" width="100%"></picture></a>

Let the model practise a use with half of the people, and it manages 28% for the other half ([26](experiments/26-the-transfer-test.md)). Varied sentences raise that to 40% ([27](experiments/27-varied-sentences.md)), and learning all facts before the practice starts brings it to 51% ([29](experiments/29-the-order.md)). A use that nobody practised has never come by itself ([25](experiments/25-mixed-writing.md)).

## All 29 experiments

### Small networks

Toy networks, built from scratch for small invented worlds. They can keep the old while they learn the new, if each new thing changes little. They combine the two only when there is too much to learn by heart.

| | The question, and what came out<img align="right" alt="" src="assets/bars/space.svg" width="217" height="1"> | Right answers<img align="right" alt="" src="assets/bars/space.svg" width="122" height="1"> |
|---:|:---|:---|
| 1 | [Can a network learn new things and keep the old?](https://mekaca.github.io/facts-to-use/01/)<br>**Not if all neurons share. Yes, if only some do.** | Old half right, neurons shared<br><img alt="" src="assets/bars/54.svg" width="160" height="16"> **54%** |
| 2 | [Can a network learn 128 topics and keep them all?](https://mekaca.github.io/facts-to-use/02/)<br>**Not with 200 neurons. Nearly, with 20,000.** | First topics right, 200 neurons<br><img alt="" src="assets/bars/39.svg" width="160" height="16"> **39%** |
| 3 | [Does a new fact combine with what is known?](https://mekaca.github.io/facts-to-use/03/)<br>**About half the time, and the old facts suffer.** | Countries of new people right<br><img alt="" src="assets/bars/53.svg" width="160" height="16"> **53%** |
| 4 | [Can a network teach itself to skip the middle step?](https://mekaca.github.io/facts-to-use/04/)<br>**Only for the people it practised with.** | Right about people it left out<br><img alt="" src="assets/bars/37.svg" width="160" height="16"> **37%** |
| 5 | [Does it help to read the same memory twice?](https://mekaca.github.io/facts-to-use/05/)<br>**A little on average, but only in one run of three.** | Right when two layers read<br><img alt="" src="assets/bars/47.svg" width="160" height="16"> **47%** |
| 6 | [Does an inner voice help a network combine facts?](https://mekaca.github.io/facts-to-use/06/)<br>**No. It never says the city, and training shuts it out.** | The voice says the right city<br><img alt="" src="assets/bars/0.svg" width="160" height="16"> **0%** |
| 7 | [What if learning by heart costs too much?](https://mekaca.github.io/facts-to-use/07/)<br>**It learns to combine, even for new people.** | Right with eight times as much<br><img alt="" src="assets/bars/71.svg" width="160" height="16"> **71%** |

### Facts in the weights

A real language model, with new facts written into its weights. It learns to say them. Asked for the next step, it mostly says them again.

| | The question, and what came out<img align="right" alt="" src="assets/bars/space.svg" width="217" height="1"> | Right answers<img align="right" alt="" src="assets/bars/space.svg" width="122" height="1"> |
|---:|:---|:---|
| 8 | [Can a model learn new facts and keep the old ones?](https://mekaca.github.io/facts-to-use/08/)<br>**Yes, with a small memory added, but only word for word.** | New facts right in a question<br><img alt="" src="assets/bars/1.svg" width="160" height="16"> **1%** |
| 9 | [Where in a sentence should a model store a new fact?](https://mekaca.github.io/facts-to-use/09/)<br>**At the person’s name.** | Right when stored at the name<br><img alt="" src="assets/bars/72.svg" width="160" height="16"> **72%** |
| 10 | [Does storing a fact at the name always work?](https://mekaca.github.io/facts-to-use/10/)<br>**It worked all three times.** | Right on average in three runs<br><img alt="" src="assets/bars/70.svg" width="160" height="16"> **70%** |
| 11 | [Can a language model use a new fact, or only repeat it?](https://mekaca.github.io/facts-to-use/11/)<br>**Only repeat it, unless it writes the city down first.** | Right about the region<br><img alt="" src="assets/bars/3.svg" width="160" height="16"> **3%** |
| 12 | [With the city put inside, can it find the region?](https://mekaca.github.io/facts-to-use/12/)<br>**Yes, if it comes early.** | Right with the city put in early<br><img alt="" src="assets/bars/63.svg" width="160" height="16"> **63%** |
| 13 | [Should a memory store the sentence or the city itself?](https://mekaca.github.io/facts-to-use/13/)<br>**The sentence is said, the city is used.** | Right region, the city stored<br><img alt="" src="assets/bars/38.svg" width="160" height="16"> **38%** |
| 14 | [Does the model still see a person, or a city?](https://mekaca.github.io/facts-to-use/14/)<br>**It describes a city.** | Describes the person as a place<br><img alt="" src="assets/bars/95.svg" width="160" height="16"> **95%** |

### Facts in the prompt

The same kind of facts, now in the prompt. Here the next step works. With many similar facts a small model mixes them up. Reading the question twice repairs that, and a larger model hardly needs it.

| | The question, and what came out<img align="right" alt="" src="assets/bars/space.svg" width="217" height="1"> | Right answers<img align="right" alt="" src="assets/bars/space.svg" width="122" height="1"> |
|---:|:---|:---|
| 15 | [Does the name carry a fact stated in the prompt?](https://mekaca.github.io/facts-to-use/15/)<br>**No. The fact stays at the city.** | Right with the name copied in<br><img alt="" src="assets/bars/0.svg" width="160" height="16"> **0%** |
| 16 | [Can a model look up facts it read one at a time?](https://mekaca.github.io/facts-to-use/16/)<br>**No. One city takes over.** | Right with 150 facts read alone<br><img alt="" src="assets/bars/4.svg" width="160" height="16"> **4%** |
| 17 | [Can each stored fact be given its place in line?](https://mekaca.github.io/facts-to-use/17/)<br>**Yes, and then it is found.** | Right with 10 facts, each placed<br><img alt="" src="assets/bars/88.svg" width="160" height="16"> **88%** |
| 18 | [Can it find the region with five people listed?](https://mekaca.github.io/facts-to-use/18/)<br>**Much less often, unless the others are hidden.** | Right region, five people listed<br><img alt="" src="assets/bars/45.svg" width="160" height="16"> **45%** |
| 19 | [Does sharper attention keep similar facts apart?](https://mekaca.github.io/facts-to-use/19/)<br>**Only a little. Choosing one fact does.** | Right region, sharper attention<br><img alt="" src="assets/bars/51.svg" width="160" height="16"> **51%** |
| 20 | [Can the model use its own choice of fact?](https://mekaca.github.io/facts-to-use/20/)<br>**Partly in one reading, fully if it reads twice.** | Right region, read twice<br><img alt="" src="assets/bars/68.svg" width="160" height="16"> **68%** |
| 21 | [Does a second reading still help with fifty people?](https://mekaca.github.io/facts-to-use/21/)<br>**Yes, most of it comes back.** | Right region, fifty and read twice<br><img alt="" src="assets/bars/58.svg" width="160" height="16"> **58%** |
| 22 | [Does a larger model have the same trouble?](https://mekaca.github.io/facts-to-use/22/)<br>**Far less of it, and it chooses in time.** | Right region, fifty people listed<br><img alt="" src="assets/bars/81.svg" width="160" height="16"> **81%** |

### The weights again

Back to the weights, with a model eight times larger. A fact still serves only the uses it was practised with. A practised use spreads to other facts more often when these come in varied sentences, and when they come first.

| | The question, and what came out<img align="right" alt="" src="assets/bars/space.svg" width="217" height="1"> | Right answers<img align="right" alt="" src="assets/bars/space.svg" width="122" height="1"> |
|---:|:---|:---|
| 23 | [Can a larger model use a fact it was trained on?](https://mekaca.github.io/facts-to-use/23/)<br>**Little better than guessing. It just repeats the city.** | Right region, fact trained in<br><img alt="" src="assets/bars/41.svg" width="160" height="16"> **41%** |
| 24 | [Does it matter how a fact is taught?](https://mekaca.github.io/facts-to-use/24/)<br>**Taught to say, it only says. Taught to use, it only uses.** | Right when used in another way<br><img alt="" src="assets/bars/12.svg" width="160" height="16"> **12%** |
| 25 | [Taught two uses at once, does a third come free?](https://mekaca.github.io/facts-to-use/25/)<br>**It looks like it, but similar words do as well.** | Right region, never practised<br><img alt="" src="assets/bars/57.svg" width="160" height="16"> **57%** |
| 26 | [Does practice with some facts help with the others?](https://mekaca.github.io/facts-to-use/26/)<br>**Now and then, and half of that is luck.** | Right colour, only others practised<br><img alt="" src="assets/bars/28.svg" width="160" height="16"> **28%** |
| 27 | [Do varied sentences make a fact easier to use?](https://mekaca.github.io/facts-to-use/27/)<br>**Yes, for a practised use. Not for one never practised.** | Right colour, varied sentences<br><img alt="" src="assets/bars/40.svg" width="160" height="16"> **40%** |
| 28 | [Does reading a fact more often make it easier to use?](https://mekaca.github.io/facts-to-use/28/)<br>**Yes, and it adds to the gain from varied sentences.** | Right colour, read twice as often<br><img alt="" src="assets/bars/42.svg" width="160" height="16"> **42%** |
| 29 | [Does it help to know the facts before practising?](https://mekaca.github.io/facts-to-use/29/)<br>**Yes. The order matters.** | Right colour, facts first<br><img alt="" src="assets/bars/40.svg" width="160" height="16"> **40%** |

## Run one

With [uv](https://docs.astral.sh/uv/) installed, this takes a few seconds and downloads no model:

```bash
git clone https://github.com/mekaca/facts-to-use
cd facts-to-use
uv run --python 3.13 code/01_paylasim_unutma.py
```

## More

- [How the experiments were run](experiments/README.md#how-they-were-run), [what turned out wrong](experiments/README.md#what-turned-out-wrong) and [the limits](experiments/README.md#limits)
- [The code and its results](code/README.md)
- [The full report](report/report.pdf), 114 pages in Turkish

The work was done between 1 and 10 November 2026 on one Apple M4 Pro computer. It has not been peer reviewed.
