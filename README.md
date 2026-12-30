<h1 align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg"><img alt="From Facts to Use" src="assets/banner-light.svg" width="880"></picture></h1>

**A fact a network has learned is not yet a fact it can use.** Teach a model that *Xiomara Varga lives in Calgary*. It already knows that Calgary is in Alberta. Can it tell which province Xiomara lives in, without saying the city first? These 29 small experiments follow that question from toy networks to a language model with four billion parameters.

## The experiments

Every stop is an experiment. Click one to open it. Seven of them can also be [played in the browser](https://mekaca.github.io/facts-to-use/): [01](https://mekaca.github.io/facts-to-use/01/), [02](https://mekaca.github.io/facts-to-use/02/), [10](https://mekaca.github.io/facts-to-use/10/), [12](https://mekaca.github.io/facts-to-use/12/), [13](https://mekaca.github.io/facts-to-use/13/), [21](https://mekaca.github.io/facts-to-use/21/) and [29](https://mekaca.github.io/facts-to-use/29/).

**Small networks** · networks built for the task

<p><a href="experiments/01-sharing-and-forgetting.md" title="01 Sharing and forgetting"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/01-dark.svg"><img alt="01 Sharing and forgetting" src="assets/stops/01-light.svg" width="104"></picture></a><a href="experiments/02-a-harder-world.md" title="02 A harder world"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/02-dark.svg"><img alt="02 A harder world" src="assets/stops/02-light.svg" width="104"></picture></a><a href="experiments/03-new-facts-meet-old.md" title="03 New facts meet old"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/03-dark.svg"><img alt="03 New facts meet old" src="assets/stops/03-light.svg" width="104"></picture></a><a href="experiments/04-thinking-aloud-during-sleep.md" title="04 Thinking aloud during sleep"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/04-dark.svg"><img alt="04 Thinking aloud during sleep" src="assets/stops/04-light.svg" width="104"></picture></a><a href="experiments/05-a-shared-memory.md" title="05 A shared memory"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/05-dark.svg"><img alt="05 A shared memory" src="assets/stops/05-light.svg" width="104"></picture></a><a href="experiments/06-inner-speech.md" title="06 Inner speech"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/06-dark.svg"><img alt="06 Inner speech" src="assets/stops/06-light.svg" width="104"></picture></a><a href="experiments/07-when-memorising-is-expensive.md" title="07 When memorising is expensive"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/07-dark.svg"><img alt="07 When memorising is expensive" src="assets/stops/07-light.svg" width="104"></picture></a></p>

**Facts in the weights** · Qwen2.5-0.5B

<p><a href="experiments/08-a-sparse-memory-in-a-real-model.md" title="08 A sparse memory in a real model"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/08-dark.svg"><img alt="08 A sparse memory in a real model" src="assets/stops/08-light.svg" width="104"></picture></a><a href="experiments/09-write-at-the-name.md" title="09 Write at the name"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/09-dark.svg"><img alt="09 Write at the name" src="assets/stops/09-light.svg" width="104"></picture></a><a href="experiments/10-three-seeds.md" title="10 Three seeds"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/10-dark.svg"><img alt="10 Three seeds" src="assets/stops/10-light.svg" width="104"></picture></a><a href="experiments/11-the-region-test.md" title="11 The region test"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/11-dark.svg"><img alt="11 The region test" src="assets/stops/11-light.svg" width="104"></picture></a><a href="experiments/12-the-patching-test.md" title="12 The patching test"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/12-dark.svg"><img alt="12 The patching test" src="assets/stops/12-light.svg" width="104"></picture></a><a href="experiments/13-writing-the-city-itself.md" title="13 Writing the city itself"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/13-dark.svg"><img alt="13 Writing the city itself" src="assets/stops/13-light.svg" width="104"></picture></a><a href="experiments/14-writing-in-two-places.md" title="14 Writing in two places"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/14-dark.svg"><img alt="14 Writing in two places" src="assets/stops/14-light.svg" width="104"></picture></a></p>

**Facts in the prompt** · Qwen2.5-0.5B, and Qwen3-4B-Base at 22

<p><a href="experiments/15-patching-from-context.md" title="15 Patching from context"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/15-dark.svg"><img alt="15 Patching from context" src="assets/stops/15-light.svg" width="104"></picture></a><a href="experiments/16-an-attention-memory.md" title="16 An attention memory"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/16-dark.svg"><img alt="16 An attention memory" src="assets/stops/16-light.svg" width="104"></picture></a><a href="experiments/17-the-binding-code.md" title="17 The binding code"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/17-dark.svg"><img alt="17 The binding code" src="assets/stops/17-light.svg" width="104"></picture></a><a href="experiments/18-the-blurred-bridge.md" title="18 The blurred bridge"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/18-dark.svg"><img alt="18 The blurred bridge" src="assets/stops/18-light.svg" width="104"></picture></a><a href="experiments/19-sharper-reading.md" title="19 Sharper reading"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/19-dark.svg"><img alt="19 Sharper reading" src="assets/stops/19-light.svg" width="104"></picture></a><a href="experiments/20-reading-again.md" title="20 Reading again"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/20-dark.svg"><img alt="20 Reading again" src="assets/stops/20-light.svg" width="104"></picture></a><a href="experiments/21-many-facts.md" title="21 Many facts"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/21-dark.svg"><img alt="21 Many facts" src="assets/stops/21-light.svg" width="104"></picture></a><a href="experiments/22-a-larger-model.md" title="22 A larger model"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/22-dark.svg"><img alt="22 A larger model" src="assets/stops/22-light.svg" width="104"></picture></a></p>

**The weights again** · Qwen3-4B-Base

<p><a href="experiments/23-the-weights-at-4b.md" title="23 The weights at 4B"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/23-dark.svg"><img alt="23 The weights at 4B" src="assets/stops/23-light.svg" width="104"></picture></a><a href="experiments/24-the-form-of-writing.md" title="24 The form of writing"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/24-dark.svg"><img alt="24 The form of writing" src="assets/stops/24-light.svg" width="104"></picture></a><a href="experiments/25-mixed-writing.md" title="25 Mixed writing"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/25-dark.svg"><img alt="25 Mixed writing" src="assets/stops/25-light.svg" width="104"></picture></a><a href="experiments/26-the-transfer-test.md" title="26 The transfer test"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/26-dark.svg"><img alt="26 The transfer test" src="assets/stops/26-light.svg" width="104"></picture></a><a href="experiments/27-varied-sentences.md" title="27 Varied sentences"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/27-dark.svg"><img alt="27 Varied sentences" src="assets/stops/27-light.svg" width="104"></picture></a><a href="experiments/28-the-dose.md" title="28 The dose"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/28-dark.svg"><img alt="28 The dose" src="assets/stops/28-light.svg" width="104"></picture></a><a href="experiments/29-the-order.md" title="29 The order"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/stops/29-dark.svg"><img alt="29 The order" src="assets/stops/29-light.svg" width="104"></picture></a></p>

## What came out

### In the prompt, facts combine, but a small model mixes them up

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/context-dark.svg"><img alt="Silent step against the number of similar facts in the prompt. The 0.5B model falls from 47 to 3 points at 50 facts, stays at 31 when it reads twice, and the 4B model goes from 70 to 55." src="assets/context-light.svg" width="880"></picture>

Points count how much more often a model picks the right region than a guess would. The small model loses the city in the middle among other people's cities ([18](experiments/18-the-blurred-bridge.md)). Reading the question a second time, guided by its own choice of fact, brings it back ([20](experiments/20-reading-again.md)). A larger model mostly manages alone ([22](experiments/22-a-larger-model.md)).

### In the weights, a fact stays a reflex

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/weights-dark.svg"><img alt="Silent step in the 4B model. A fact in the prompt scores 70 points above chance, word similarity alone 28, a fact written into the weights 18." src="assets/weights-light.svg" width="880"></picture>

A fact trained into the larger model is recalled 99% of the time and still does not combine ([23](experiments/23-the-weights-at-4b.md)). It serves only the uses it was written with ([24](experiments/24-the-form-of-writing.md), [25](experiments/25-mixed-writing.md)). Scale does not repair this side.

### A taught use spreads further when the facts are already there

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/transfer-dark.svg"><img alt="Transfer to people the use was not taught for. With fixed sentences 13, 25 and 27 points, with varied sentences 26, 38 and 38. The people it was taught for reach 98." src="assets/transfer-light.svg" width="880"></picture>

Teach a use of the facts for half of the people, and the other half barely gains ([26](experiments/26-the-transfer-test.md)). Writing the facts in varied sentences helps ([27](experiments/27-varied-sentences.md)), and so does writing them before the use is taught ([29](experiments/29-the-order.md)). Together they reach about two fifths of what the taught half does.

## Run one

With [uv](https://docs.astral.sh/uv/) installed, this takes a few seconds and downloads no model:

```bash
git clone https://github.com/mekaca/facts-to-use
cd facts-to-use
uv run --python 3.13 code/01_paylasim_unutma.py
```

## More

- [Everything in one table](experiments/README.md#all-29-in-one-table), with [how the experiments were run](experiments/README.md#how-they-were-run), [what turned out wrong](experiments/README.md#what-turned-out-wrong) and [the limits](experiments/README.md#limits)
- [The code and its results](code/README.md)
- [The full report](report/report.pdf), 114 pages in Turkish

The work was done between 1 and 10 November 2026 on one Apple M4 Pro machine. It has not been peer reviewed.
