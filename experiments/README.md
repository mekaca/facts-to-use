# The experiments

Every experiment has a room in [the house](../README.md) that you can play with, and a page of its own with the record. This page has the details that hold for all of them.

## The question

| | The question | What the model has to do |
|---|---|---|
| **Recall** | Where does Xiomara live? | give the new fact back |
| **Two steps, spoken** | Which city, and which province? | say the city, then build on what it just said |
| **The silent step** | Which province? | pass through the city without saying it |

The silent step is the real test. A model that passes it holds the new fact as a relation that its other knowledge can connect to. In the language-model experiments the people are invented, the cities are real, and the model was checked beforehand to know where each city is.

From experiment 16 on, the silent step is mostly scored in **points above chance**: how much more often the model prefers the right region over the other regions of the same country than a guess would.

## All 29 in one table

### Small networks, 1 to 7

| Go&nbsp;in&nbsp;and&nbsp;play | The question, and what came out |
|:---:|---|
| <a href="https://mekaca.github.io/facts-to-use/01/" title="Draw a mountain range. A tiny network will try to remember it."><img alt="Room 1: The mountain window" src="../assets/house/01.svg" width="124"></a> | **[Sharing and forgetting](01-sharing-and-forgetting.md)**<br>*Is sharing the source of both generalisation and forgetting?*<br>Sparse codes do not forget but only memorise. Dense codes generalise but forget. In between, with roughly 17 to 35% of the units active, a network generalises without forgetting. |
| <a href="https://mekaca.github.io/facts-to-use/02/" title="Pull the quilt wider until its colours start to run."><img alt="Room 2: The quilt" src="../assets/house/02.svg" width="124"></a> | **[A harder world](02-a-harder-world.md)**<br>*Does that middle band survive when the world holds many unrelated topics?*<br>Not in a small network. With 200 units the error grows from 0.13 at 4 topics to 1.51 at 128, worse than knowing nothing. With 20,000 units and 0.5% of them active, learning in sequence comes close to learning everything mixed. |
| <a href="https://mekaca.github.io/facts-to-use/03/" title="Two hundred newcomers arrive tonight. Whose lights go out?"><img alt="Room 3: The town at night" src="../assets/house/03.svg" width="124"></a> | **[New facts meet old](03-new-facts-meet-old.md)**<br>*Does newly written knowledge combine with old knowledge?*<br>It seemed to. A sparse memory reached 45% on the silent step for new people, close to the 50% of mixed training, and a sleep phase kept 98.5% of the old facts. Experiment 06 later showed that a model in this world memorises instead of combining, so the combining part was withdrawn. |
| <a href="https://mekaca.github.io/facts-to-use/04/" title="Choose who practises in their sleep. Then wake everyone."><img alt="Room 4: The dormitory" src="../assets/house/04.svg" width="124"></a> | **[Thinking aloud during sleep](04-thinking-aloud-during-sleep.md)**<br>*Can a model learn to answer silently from its own spoken answers?*<br>Only for the people it practised on, where it reached 99.7%. For the other new people it stayed at 37%. The practice was memorised, not carried over. |
| <a href="https://mekaca.github.io/facts-to-use/05/" title="The headline says it works. Look at it through the glass."><img alt="Room 5: The front page" src="../assets/house/05.svg" width="124"></a> | **[A shared memory](05-a-shared-memory.md)**<br>*Does reading the same memory at two depths make facts combine?*<br>Not reliably. New people rise from 41 to 47%, and the whole gain comes from one of the three seeds. Where a fact is stored is not the bottleneck on its own. |
| <a href="https://mekaca.github.io/facts-to-use/06/" title="Hold the door open. Training wants it shut."><img alt="Room 6: The closing door" src="../assets/house/06.svg" width="124"></a> | **[Inner speech](06-inner-speech.md)**<br>*Does an inner-speech channel that turns the middle result into words help?*<br>No. Training closed the channel, and it never said the city. A closer look explained why: in this world the model had never combined facts at all. It had memorised the answers. |
| <a href="https://mekaca.github.io/facts-to-use/07/" title="When is it cheaper to think than to memorise?"><img alt="Room 7: The notebook" src="../assets/house/07.svg" width="124"></a> | **[When memorising is expensive](07-when-memorising-is-expensive.md)**<br>*Does a model learn to combine when memorising is expensive?*<br>Yes. With eight attributes per city the silent step reaches 71%, against 38% with one. After a long sleep all old facts are kept and new people reach 58%. So the first stage ends with this answer: what was missing is not a part of the network but a pressure to combine. |

### Facts in the weights, 8 to 14

| Go&nbsp;in&nbsp;and&nbsp;play | The question, and what came out |
|:---:|---|
| <a href="https://mekaca.github.io/facts-to-use/08/" title="The fact is in there. Find the words that open it."><img alt="Room 8: The safe" src="../assets/house/08.svg" width="124"></a> | **[A sparse memory in a real model](08-a-sparse-memory-in-a-real-model.md)**<br>*Do these results carry over to a real language model?*<br>Only the protection does. Training all weights made the model answer with taught cities almost everywhere, and the capitals it knew fell to 33%. A sparse memory damaged nothing, but the new fact stayed locked inside the sentence it was taught in. |
| <a href="https://mekaca.github.io/facts-to-use/09/" title="Ink one word or all of them. Which print comes out sharp?"><img alt="Room 9: The print shop" src="../assets/house/09.svg" width="124"></a> | **[Write at the name](09-write-at-the-name.md)**<br>*Does writing the fact only at the name, in an early layer, help?*<br>Yes. The new fact is recalled 72% of the time, against 5% when it is written at every word of the sentence. |
| <a href="https://mekaca.github.io/facts-to-use/10/" title="Mark the exam of a model that was just taught 150 new facts."><img alt="Room 10: The exam" src="../assets/house/10.svg" width="124"></a> | **[Three seeds](10-three-seeds.md)**<br>*Does experiment 09 hold over three seeds?*<br>Yes. Writing at the name gives 70% recall and 63% on two spoken steps, against 9 and 11% when writing at every word. Old facts stay untouched in both. All seven criteria held in every seed. |
| <a href="https://mekaca.github.io/facts-to-use/11/" title="Ask it which province. It keeps telling you the city."><img alt="Room 11: The interrogation" src="../assets/house/11.svg" width="124"></a> | **[The region test](11-the-region-test.md)**<br>*Does silent success on the country really go through the city?*<br>Probably not. Asked for the region, which depends on the city, the model gets 3% right, where a guess gets 2%. It names the person's city instead. The earlier success on countries was most likely a shortcut. |
| <a href="https://mekaca.github.io/facts-to-use/12/" title="Hand the city in at the right floor, before the doors close."><img alt="Room 12: The lift" src="../assets/house/12.svg" width="124"></a> | **[The patching test](12-the-patching-test.md)**<br>*Can the model take the second step silently if the city is put in place for it?*<br>Yes, in the first half of the network. With the city's own representation at layers 8 to 10, the model finds the region 61 to 63% of the time, against 11% without it. After layer 12 the window closes. |
| <a href="https://mekaca.github.io/facts-to-use/13/" title="The closer a portrait gets to the city, the harder it is to say its name."><img alt="Room 13: The portrait" src="../assets/house/13.svg" width="124"></a> | **[Writing the city itself](13-writing-the-city-itself.md)**<br>*Does training the memory toward the city's representation help?*<br>It trades one thing for another. The closer the name gets to the city, the more the model reasons through the city, and the less it can say it. |
| <a href="https://mekaca.github.io/facts-to-use/14/" title="Look up Xiomara Varga. The entry is under places."><img alt="Room 14: The encyclopaedia" src="../assets/house/14.svg" width="124"></a> | **[Writing in two places](14-writing-in-two-places.md)**<br>*Does putting the two writes in separate places solve it?*<br>No arrangement met the criterion set in advance. The test did show what the two writes are. One teaches a reflex: say the city. The other turns the person into the city. Asked to complete *Xiomara Varga is a*, the model wrote *city in the province of Alberta*. |

### Facts in the prompt, 15 to 22

| Go&nbsp;in&nbsp;and&nbsp;play | The question, and what came out |
|:---:|---|
| <a href="https://mekaca.github.io/facts-to-use/15/" title="Send a word through and see which suitcase is empty."><img alt="Room 15: The luggage scanner" src="../assets/house/15.svg" width="124"></a> | **[Patching from context](15-patching-from-context.md)**<br>*When the fact is in the prompt, does the name carry the relation?*<br>No. Copying the name's inner state out of such a prompt did nothing at any layer. The model finds the answer at the moment it is asked, by looking back at the city. |
| <a href="https://mekaca.github.io/facts-to-use/16/" title="Everybody gets the same ticket. Guess whose coat you get."><img alt="Room 16: The cloakroom" src="../assets/house/16.svg" width="124"></a> | **[An attention memory](16-an-attention-memory.md)**<br>*Can facts be encoded one by one and kept in a memory read by attention?*<br>No. With 150 facts stored one by one, recall is at most 4%, and most people are given the same city. Encoded alone, every fact looks like the first one in line. |
| <a href="https://mekaca.github.io/facts-to-use/17/" title="Let a few ghosts stand in line in front of you."><img alt="Room 17: The waiting line" src="../assets/house/17.svg" width="124"></a> | **[The binding code](17-the-binding-code.md)**<br>*Can the code that keeps facts apart be supplied when they are written?*<br>Yes. The code is a place in line: first fact, second fact. A stored fact that is given its place works about as well as text read together. The silent step still fades after two to five facts. |
| <a href="https://mekaca.github.io/facts-to-use/18/" title="Drop other cities into the water and watch yours fade."><img alt="Room 18: The glass" src="../assets/house/18.svg" width="124"></a> | **[The blurred bridge](18-the-blurred-bridge.md)**<br>*Why does the silent step fade with a few similar facts?*<br>The city in the middle gets mixed with the cities of the other facts. With five facts, about a quarter of it comes from them. Hiding the others in the second half of the network brings the step back. |
| <a href="https://mekaca.github.io/facts-to-use/19/" title="Focus as hard as you like. Then pick one person."><img alt="Room 19: The camera" src="../assets/house/19.svg" width="124"></a> | **[Sharper reading](19-sharper-reading.md)**<br>*Does sharpening attention fix it?*<br>Only a little. Choosing the right fact first and reading that one alone fixes it fully. The model could make this choice itself: layer 16 points to the right fact 98 to 99% of the time. |
| <a href="https://mekaca.github.io/facts-to-use/20/" title="Black out what you do not need. Then read again."><img alt="Room 20: The black marker" src="../assets/house/20.svg" width="124"></a> | **[Reading again](20-reading-again.md)**<br>*Is the model's own choice enough as a gate?*<br>Yes, if it reads the question a second time. The result then equals being told the right fact. Within a single reading the gate closes about two thirds of the gap, because the damage starts before the choice is made. |
| <a href="https://mekaca.github.io/facts-to-use/21/" title="Fifty people, one question. Swing the light."><img alt="Room 21: The theatre" src="../assets/house/21.svg" width="124"></a> | **[Many facts](21-many-facts.md)**<br>*Does the gate work with many facts?*<br>Yes. Among 50 facts the silent step rises from 3 to 31 points above chance, and the model still picks the right fact 94% of the time. |
| <a href="https://mekaca.github.io/facts-to-use/22/" title="Throw fifty facts to a small juggler and a big one."><img alt="Room 22: The jugglers" src="../assets/house/22.svg" width="124"></a> | **[A larger model](22-a-larger-model.md)**<br>*Do these findings hold in a model eight times larger?*<br>Mostly not. Among 50 facts the larger model keeps 78% of its single-fact level on the silent step and recalls everything. It makes its choice in time, so it needs no second reading. |

### The weights again, 23 to 29

| Go&nbsp;in&nbsp;and&nbsp;play | The question, and what came out |
|:---:|---|
| <a href="https://mekaca.github.io/facts-to-use/23/" title="Tap the knee. It always says the same thing."><img alt="Room 23: The reflex" src="../assets/house/23.svg" width="124"></a> | **[The weights at 4B](23-the-weights-at-4b.md)**<br>*Does a fact written into the weights combine in the larger model?*<br>No. It is recalled 99% of the time, yet the silent step is only 18 points above chance, against 70 with the fact in the prompt. Word similarity alone gives 28. Scale does not repair this side. |
| <a href="https://mekaca.github.io/facts-to-use/24/" title="A fact has a shape. Try it in the other hole."><img alt="Room 24: The shape box" src="../assets/house/24.svg" width="124"></a> | **[The form of writing](24-the-form-of-writing.md)**<br>*Does writing the fact in another form change this?*<br>No. Each form works only for its own use. A fact written as statements is recalled and useless in the colour task. A fact written through the colour task works there and can hardly be stated. |
| <a href="https://mekaca.github.io/facts-to-use/25/" title="Turn the block until two shadows read. Then look at the third."><img alt="Room 25: The three shadows" src="../assets/house/25.svg" width="124"></a> | **[Mixed writing](25-mixed-writing.md)**<br>*Does writing a fact through two uses at once bring a third?*<br>No. Both taught uses hold, at 97 and 99%. The untaught silent step stays where word similarity puts it without any model. A trial run had shown 47 points, and the full run did not repeat it. |
| <a href="https://mekaca.github.io/facts-to-use/26/" title="Teach half of the room. Does it spread to the other half?"><img alt="Room 26: The yawn" src="../assets/house/26.svg" width="124"></a> | **[The transfer test](26-the-transfer-test.md)**<br>*Does a use taught for some people transfer to the facts of others?*<br>Very little. The half that was taught the colour task masters it. The other half, whose facts are written just as well, gains 13 points. |
| <a href="https://mekaca.github.io/facts-to-use/27/" title="Pull the lever. Hardly ever the same sentence twice."><img alt="Room 27: The sentence machine" src="../assets/house/27.svg" width="124"></a> | **[Varied sentences](27-varied-sentences.md)**<br>*Does writing the facts in varied sentences increase this transfer?*<br>It doubles it, with the same amount of writing. The expectation written beforehand, a gain of less than 10 points, was wrong. It is still about a quarter of what the taught half reaches. |
| <a href="https://mekaca.github.io/facts-to-use/28/" title="Double the dose. How far does it spread?"><img alt="Room 28: The pharmacy" src="../assets/house/28.svg" width="124"></a> | **[The dose](28-the-dose.md)**<br>*Does writing more increase it too?*<br>Yes, by about as much, and with both kinds of sentences, so the two effects add up. The dose was planned as four times the writing. Training finished sooner than expected, so it came to about twice. |
| <a href="https://mekaca.github.io/facts-to-use/29/" title="Same ingredients, other order. Which cake rises?"><img alt="Room 29: The bakery" src="../assets/house/29.svg" width="124"></a> | **[The order](29-the-order.md)**<br>*Is that gain due to the amount, or to the facts being written earlier?*<br>Mostly to the order. With almost the same amount of writing, putting the facts in place before the use is taught gives as much as writing twice as much. The expectation that order would not matter was wrong. |

## How they were run

- **Criteria first.** From experiment 10 on, every script opens with the criteria that were written before the full run, and often with the expected outcome.
- **A short trial, then the full run.** Whatever changed after a trial is listed at the top of the script.
- **Seeds.** Experiments 01 and 02 use ten seeds, 06, 08 and 09 one, all the others three.
- **Controls.** Chance is computed inside each country. A baseline without any model measures how far word similarity alone gets. After writing, known capitals and city regions are asked again to see what was damaged, and the 4B experiments also test people whose facts were never written.
- **Nothing is dropped.** Failed criteria, wrong expectations and withdrawn claims stay in the scripts and on these pages.

## What turned out wrong

| The claim | Where | What happened to it |
|---|---|---|
| New facts combine with old ones in the toy world | 03 to 05 | Withdrawn. That model memorised its answers, as [6](06-inner-speech.md) showed |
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
