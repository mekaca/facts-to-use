# The experiments

Every experiment has a page where you can [guess the result first](https://mekaca.github.io/facts-to-use/#experiments), and a record in this folder. This page holds what is true for all of them.

## What the model is asked

| | For example | What it has to do |
|---|---|---|
| **The new fact** | Where does Xiomara Varga live? | give back what it was taught |
| **In two steps** | Where does Xiomara Varga live, and which region is that in? | write the city down, then go on from its own words |
| **In one step** | In which region does Xiomara Varga live? | get to the region without naming the city |

The last question is the real test. A model that passes it holds the new fact in a form that its other knowledge can connect to. In the language-model experiments the people are invented, the cities are real, and the model was asked beforehand which region each city is in.

These pages give plain percentages. From experiment 16 on, the scripts and the report mostly count in **points above chance**: how much more often the model prefers the right region over the other regions of the same country than a guess would.

## The records

### Small networks

1. [Can a network learn new things and keep the old?](01-sharing-and-forgetting.md)
2. [Can a network learn 128 topics and keep them all?](02-a-harder-world.md)
3. [Does a new fact combine with what is known?](03-new-facts-meet-old.md)
4. [Can a network teach itself to skip the middle step?](04-thinking-aloud-during-sleep.md)
5. [Does it help to read the same memory twice?](05-a-shared-memory.md)
6. [Does an inner voice help a network combine facts?](06-inner-speech.md)
7. [What if learning by heart costs too much?](07-when-memorising-is-expensive.md)

### Facts in the weights

8. [Can a model learn new facts and keep the old ones?](08-a-sparse-memory-in-a-real-model.md)
9. [Where in a sentence should a model store a new fact?](09-write-at-the-name.md)
10. [Does storing a fact at the name always work?](10-three-seeds.md)
11. [Can a language model use a new fact, or only repeat it?](11-the-region-test.md)
12. [With the city put inside, can it find the region?](12-the-patching-test.md)
13. [Should a memory store the sentence or the city itself?](13-writing-the-city-itself.md)
14. [Does the model still see a person, or a city?](14-writing-in-two-places.md)

### Facts in the prompt

15. [Does the name carry a fact stated in the prompt?](15-patching-from-context.md)
16. [Can a model look up facts it read one at a time?](16-an-attention-memory.md)
17. [Can each stored fact be given its place in line?](17-the-binding-code.md)
18. [Can it find the region with five people listed?](18-the-blurred-bridge.md)
19. [Does sharper attention keep similar facts apart?](19-sharper-reading.md)
20. [Can the model use its own choice of fact?](20-reading-again.md)
21. [Does a second reading still help with fifty people?](21-many-facts.md)
22. [Does a larger model have the same trouble?](22-a-larger-model.md)

### The weights again

23. [Can a larger model use a fact it was trained on?](23-the-weights-at-4b.md)
24. [Does it matter how a fact is taught?](24-the-form-of-writing.md)
25. [Taught two uses at once, does a third come free?](25-mixed-writing.md)
26. [Does practice with some facts help with the others?](26-the-transfer-test.md)
27. [Do varied sentences make a fact easier to use?](27-varied-sentences.md)
28. [Does reading a fact more often make it easier to use?](28-the-dose.md)
29. [Does it help to know the facts before practising?](29-the-order.md)

## How they were run

- **Criteria first.** From experiment 10 on, every script opens with the criteria that were written before the full run, and often with the expected outcome.
- **A short trial, then the full run.** Whatever changed after a trial is listed at the top of the script.
- **Repeated runs.** Experiments 1 and 2 were run ten times with different random starts, 6, 8 and 9 once, all the others three times.
- **Controls.** Chance is computed inside each country. Word similarity alone, without any model, shows how far one gets without understanding. After teaching, known capitals and regions are asked again to see what was damaged, and the experiments with the larger model also ask about people it was never told about.
- **Nothing is dropped.** Failed criteria, wrong expectations and withdrawn claims stay in the scripts and on these pages.

## What turned out wrong

| The claim | Where | What happened to it |
|---|---|---|
| New facts combine with old ones in the small networks | 3 to 5 | Withdrawn. Those networks had learned their answers by heart, as [6](06-inner-speech.md) showed |
| Getting the country right without naming the city means that the model takes both steps | 8 to 10 | Most likely a shortcut that never passes through the city ([11](11-the-region-test.md)) |
| Mixing up several facts is a weakness of language models in general | 18 to 21 | Mostly of the small one ([22](22-a-larger-model.md)) |
| Teaching a fact in two ways brings out a use that was never taught, at 47 points above chance | trial of [25](25-mixed-writing.md) | The full run gave 30, about what similar words give |
| Varied sentences will add fewer than 10 points | expectation for [27](27-varied-sentences.md) | They added 13 |
| Three extra reading steps in each round mean four times the reading | design of [28](28-the-dose.md) | Training finished sooner, so it came to 1.7 and 2.2 times |
| Learning the facts first will not help | expectation for [29](29-the-order.md) | It added 12 points with both kinds of sentences |

## Limits

- Three runs for most results, and intervals that are often wide.
- One kind of relation, from a person to a city to a region. Longer chains, comparisons and reversed questions were not tested.
- One language model per size, so the effect of size cannot be separated from how each model was trained.
- In the larger model, facts were taught only through small added weights (LoRA). Training all its weights, or a much lower learning rate, was not tried.
- English prompts only, and no peer review.

## Related work

- Allen-Zhu and Li, [*Knowledge Storage and Extraction*](https://arxiv.org/abs/2309.14316). A fact written in a single form can hardly be extracted later; varied writing changes that.
- Jiang et al., [*Instruction-tuned Language Models are Better Knowledge Learners*](https://arxiv.org/abs/2402.12847). Teaching the questions before the documents helps. Experiment 29 finds the opposite order helpful, in a setting where writing continues while the use is taught.
- Feng et al., [*Extractive Structures Learned in Pretraining Enable Generalization on Finetuned Facts*](https://arxiv.org/abs/2412.04614). Facts taught before what follows from them, or mixed with it, carry over to new people better than the reverse order. They explained this before us: a model learns to read a fact only if it already holds it, and otherwise learns the answer by heart. We missed this when we first wrote up experiment 29.
- Biran et al., [*Hopping Too Late*](https://doi.org/10.18653/v1/2024.emnlp-main.781). The entity in the middle is resolved too late for the second step.
- Balesni et al., [*Lessons from Studying Two-Hop Latent Reasoning*](https://arxiv.org/abs/2411.16353). A fine-tuned fact and a natural one combine silently only in part.
- Wang et al., [*Grokked Transformers are Implicit Reasoners*](https://arxiv.org/abs/2405.15071). Whether a network combines or memorises depends on which circuit is more efficient.
- Lampinen et al., [*On the Generalization of Language Models from In-Context Learning and Finetuning*](https://arxiv.org/abs/2505.00661). Fine-tuned facts generalise more narrowly than facts in the prompt.
- Zhong et al., [*MQuAKE*](https://doi.org/10.18653/v1/2023.emnlp-main.971). Edited facts are recalled but rarely carry over to multi-step questions.
