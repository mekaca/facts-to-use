# The experiments

The [front page](../README.md) shows the same experiments as a map. This page has the details that hold for all of them.

## The question

| | The question | What the model has to do |
|---|---|---|
| **Recall** | Where does Xiomara live? | give the new fact back |
| **Two steps, spoken** | Which city, and which province? | say the city, then build on what it just said |
| **The silent step** | Which province? | pass through the city without saying it |

The silent step is the real test. A model that passes it holds the new fact as a relation that its other knowledge can connect to. In the language-model experiments the people are invented, the cities are real, and the model was checked beforehand to know where each city is.

From experiment 16 on, the silent step is mostly scored in **points above chance**: how much more often the model prefers the right region over the other regions of the same country than a guess would.

## All 29 in one table

### Small networks, 01 to 07

| No. | Experiment | What came out |
|---|---|---|
| 01 | [Sharing and forgetting](01-sharing-and-forgetting.md)<br>Is sharing the source of both generalisation and forgetting? | Sparse codes do not forget but only memorise. Dense codes generalise but forget. In between, with roughly 17 to 35% of the units active, a network generalises without forgetting. |
| 02 | [A harder world](02-a-harder-world.md)<br>Does that middle band survive when the world holds many unrelated topics? | Not in a small network. With 200 units the error grows from 0.13 at 4 topics to 1.51 at 128, worse than knowing nothing. With 20,000 units and 0.5% of them active, learning in sequence comes close to learning everything mixed. |
| 03 | [New facts meet old](03-new-facts-meet-old.md)<br>Does newly written knowledge combine with old knowledge? | It seemed to. A sparse memory reached 45% on the silent step for new people, close to the 50% of mixed training, and a sleep phase kept 98.5% of the old facts. Experiment 06 later showed that a model in this world memorises instead of combining, so the combining part was withdrawn. |
| 04 | [Thinking aloud during sleep](04-thinking-aloud-during-sleep.md)<br>Can a model learn to answer silently from its own spoken answers? | Only for the people it practised on, where it reached 99.7%. For the other new people it stayed at 37%. The practice was memorised, not carried over. |
| 05 | [A shared memory](05-a-shared-memory.md)<br>Does reading the same memory at two depths make facts combine? | Not reliably. New people rise from 41 to 47%, and the whole gain comes from one of the three seeds. Where a fact is stored is not the bottleneck on its own. |
| 06 | [Inner speech](06-inner-speech.md)<br>Does an inner-speech channel that turns the middle result into words help? | No. Training closed the channel, and it never said the city. A closer look explained why: in this world the model had never combined facts at all. It had memorised the answers. |
| 07 | [When memorising is expensive](07-when-memorising-is-expensive.md)<br>Does a model learn to combine when memorising is expensive? | Yes. With eight attributes per city the silent step reaches 71%, against 38% with one. After a long sleep all old facts are kept and new people reach 58%. So the first stage ends with this answer: what was missing is not a part of the network but a pressure to combine. |

### Facts in the weights, 08 to 14

| No. | Experiment | What came out |
|---|---|---|
| 08 | [A sparse memory in a real model](08-a-sparse-memory-in-a-real-model.md)<br>Do these results carry over to a real language model? | Only the protection does. Training all weights made the model answer with taught cities almost everywhere, and the capitals it knew fell to 33%. A sparse memory damaged nothing, but the new fact stayed locked inside the sentence it was taught in. |
| 09 | [Write at the name](09-write-at-the-name.md)<br>Does writing the fact only at the name, in an early layer, help? | Yes. The new fact is recalled 72% of the time, against 5% when it is written at every word of the sentence. |
| 10 | [Three seeds](10-three-seeds.md)<br>Does experiment 09 hold over three seeds? | Yes. Writing at the name gives 70% recall and 63% on two spoken steps, against 9 and 11% when writing at every word. Old facts stay untouched in both. All seven criteria held in every seed. |
| 11 | [The region test](11-the-region-test.md)<br>Does silent success on the country really go through the city? | Probably not. Asked for the region, which depends on the city, the model gets 3% right, where a guess gets 2%. It names the person's city instead. The earlier success on countries was most likely a shortcut. |
| 12 | [The patching test](12-the-patching-test.md)<br>Can the model take the second step silently if the city is put in place for it? | Yes, in the first half of the network. With the city's own representation at layers 8 to 10, the model finds the region 61 to 63% of the time, against 11% without it. After layer 12 the window closes. |
| 13 | [Writing the city itself](13-writing-the-city-itself.md)<br>Does training the memory toward the city's representation help? | It trades one thing for another. The closer the name gets to the city, the more the model reasons through the city, and the less it can say it. |
| 14 | [Writing in two places](14-writing-in-two-places.md)<br>Does putting the two writes in separate places solve it? | No arrangement met the criterion set in advance. The test did show what the two writes are. One teaches a reflex: say the city. The other turns the person into the city. Asked to complete *Xiomara Varga is a*, the model wrote *city in the province of Alberta*. |

### Facts in the prompt, 15 to 22

| No. | Experiment | What came out |
|---|---|---|
| 15 | [Patching from context](15-patching-from-context.md)<br>When the fact is in the prompt, does the name carry the relation? | No. Copying the name's inner state out of such a prompt did nothing at any layer. The model finds the answer at the moment it is asked, by looking back at the city. |
| 16 | [An attention memory](16-an-attention-memory.md)<br>Can facts be encoded one by one and kept in a memory read by attention? | No. With 150 facts stored one by one, recall is at most 4%, and most people are given the same city. Encoded alone, every fact looks like the first one in line. |
| 17 | [The binding code](17-the-binding-code.md)<br>Can the code that keeps facts apart be supplied when they are written? | Yes. The code is a place in line: first fact, second fact. A stored fact that is given its place works about as well as text read together. The silent step still fades after two to five facts. |
| 18 | [The blurred bridge](18-the-blurred-bridge.md)<br>Why does the silent step fade with a few similar facts? | The city in the middle gets mixed with the cities of the other facts. With five facts, about a quarter of it comes from them. Hiding the others in the second half of the network brings the step back. |
| 19 | [Sharper reading](19-sharper-reading.md)<br>Does sharpening attention fix it? | Only a little. Choosing the right fact first and reading that one alone fixes it fully. The model could make this choice itself: layer 16 points to the right fact 98 to 99% of the time. |
| 20 | [Reading again](20-reading-again.md)<br>Is the model's own choice enough as a gate? | Yes, if it reads the question a second time. The result then equals being told the right fact. Within a single reading the gate closes about two thirds of the gap, because the damage starts before the choice is made. |
| 21 | [Many facts](21-many-facts.md)<br>Does the gate work with many facts? | Yes. Among 50 facts the silent step rises from 3 to 31 points above chance, and the model still picks the right fact 94% of the time. |
| 22 | [A larger model](22-a-larger-model.md)<br>Do these findings hold in a model eight times larger? | Mostly not. Among 50 facts the larger model keeps 78% of its single-fact level on the silent step and recalls everything. It makes its choice in time, so it needs no second reading. |

### The weights again, 23 to 29

| No. | Experiment | What came out |
|---|---|---|
| 23 | [The weights at 4B](23-the-weights-at-4b.md)<br>Does a fact written into the weights combine in the larger model? | No. It is recalled 99% of the time, yet the silent step is only 18 points above chance, against 70 with the fact in the prompt. Word similarity alone gives 28. Scale does not repair this side. |
| 24 | [The form of writing](24-the-form-of-writing.md)<br>Does writing the fact in another form change this? | No. Each form works only for its own use. A fact written as statements is recalled and useless in the colour task. A fact written through the colour task works there and can hardly be stated. |
| 25 | [Mixed writing](25-mixed-writing.md)<br>Does writing a fact through two uses at once bring a third? | No. Both taught uses hold, at 97 and 99%. The untaught silent step stays where word similarity puts it without any model. A trial run had shown 47 points, and the full run did not repeat it. |
| 26 | [The transfer test](26-the-transfer-test.md)<br>Does a use taught for some people transfer to the facts of others? | Very little. The half that was taught the colour task masters it. The other half, whose facts are written just as well, gains 13 points. |
| 27 | [Varied sentences](27-varied-sentences.md)<br>Does writing the facts in varied sentences increase this transfer? | It doubles it, with the same amount of writing. The expectation written beforehand, a gain of less than 10 points, was wrong. It is still about a quarter of what the taught half reaches. |
| 28 | [The dose](28-the-dose.md)<br>Does writing more increase it too? | Yes, by about as much, and with both kinds of sentences, so the two effects add up. The dose was planned as four times the writing. Training finished sooner than expected, so it came to about twice. |
| 29 | [The order](29-the-order.md)<br>Is that gain due to the amount, or to the facts being written earlier? | Mostly to the order. With almost the same amount of writing, putting the facts in place before the use is taught gives as much as writing twice as much. The expectation that order would not matter was wrong. |

## How they were run

- **Criteria first.** From experiment 10 on, every script opens with the criteria that were written before the full run, and often with the expected outcome.
- **A short trial, then the full run.** Whatever changed after a trial is listed at the top of the script.
- **Seeds.** Experiments 01 and 02 use ten seeds, 06, 08 and 09 one, all the others three.
- **Controls.** Chance is computed inside each country. A baseline without any model measures how far word similarity alone gets. After writing, known capitals and city regions are asked again to see what was damaged, and the 4B experiments also test people whose facts were never written.
- **Nothing is dropped.** Failed criteria, wrong expectations and withdrawn claims stay in the scripts and on these pages.

## What turned out wrong

| The claim | Where | What happened to it |
|---|---|---|
| New facts combine with old ones in the toy world | 03 to 05 | Withdrawn. That model memorised its answers, as [06](06-inner-speech.md) showed |
| Getting the country right without saying the city means two silent steps | 08 to 10 | Most likely a shortcut that never passes through the city ([11](11-the-region-test.md)) |
| Losing the silent step among several facts is a general weakness of language models | 18 to 21 | Mostly a weakness of the small one ([22](22-a-larger-model.md)) |
| Writing a fact in two forms brings out an untaught use, at 47 points | trial of [25](25-mixed-writing.md) | The full run gave 30, the level of word similarity |
| Varied sentences will add fewer than 10 points | expectation for [27](27-varied-sentences.md) | They added 13 |
| Three extra writing steps per round mean four times the writing | design of [28](28-the-dose.md) | Training stopped sooner, so it came to 1.7 and 2.2 times |
| Writing the facts first will not help | expectation for [29](29-the-order.md) | It added 12 points with both kinds of sentences |

## Limits

- Three seeds for most results, and intervals that are often wide.
- One kind of relation, person to city to region. Longer chains, comparisons and reversed questions were not tested.
- One language model per size, so the effect of scale cannot be separated from the training recipe.
- Facts reached the 4B weights through LoRA only. Full fine-tuning and a truly low learning rate were not tried there.
- English prompts only, and no peer review.

## Related work

- Allen-Zhu and Li, [*Knowledge Storage and Extraction*](https://arxiv.org/abs/2309.14316). A fact written in a single form can hardly be extracted later; varied writing changes that.
- Jiang et al., [*Instruction-tuned Language Models are Better Knowledge Learners*](https://arxiv.org/abs/2402.12847). Teaching the questions before the documents helps. Experiment 29 finds the opposite order helpful, in a setting where writing continues while the use is taught.
- Biran et al., [*Hopping Too Late*](https://doi.org/10.18653/v1/2024.emnlp-main.781). The entity in the middle is resolved too late for the second step.
- Balesni et al., [*Lessons from Studying Two-Hop Latent Reasoning*](https://arxiv.org/abs/2411.16353). A fine-tuned fact and a natural one combine silently only in part.
- Wang et al., [*Grokked Transformers are Implicit Reasoners*](https://arxiv.org/abs/2405.15071). Whether a network combines or memorises depends on which circuit is more efficient.
- Lampinen et al., [*On the Generalization of Language Models from In-Context Learning and Finetuning*](https://arxiv.org/abs/2505.00661). Fine-tuned facts generalise more narrowly than facts in the prompt.
- Zhong et al., [*MQuAKE*](https://doi.org/10.18653/v1/2023.emnlp-main.971). Edited facts are recalled but rarely carry over to multi-step questions.
