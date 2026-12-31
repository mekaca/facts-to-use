# 2. Can a network learn 128 topics and keep them all?

**Not with 200 neurons. Nearly, with 20,000.**

Storing each thing in a few neurons kept old knowledge safe. Now there are 128 topics, each with its own answer: 64 are learned first, 64 later. Do the first ones survive?

<a href="https://mekaca.github.io/facts-to-use/02/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/02-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/02-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/02-dark.webp"><img alt="Can a network learn 128 topics and keep them all? Not with 200 neurons. Nearly, with 20,000. First topics right, 200 neurons: 39%." src="../assets/02-light.webp" width="100%"></picture></a>

| With 200 neurons | First topics right |
|---|---|
| 4 topics to learn | <img alt="" src="../assets/bars/82-15.svg" width="160" height="16"> **82%** |
| 128 topics to learn<br><sub>Knowing nothing would give 36%.</sub> | <img alt="" src="../assets/bars/39-36.svg" width="160" height="16"> **39%** |
| **With 20,000 neurons** | <sub>tick: knowing nothing</sub> |
| 128 topics to learn<br><sub>Each answer is spread over 100 neurons.</sub> | <img alt="" src="../assets/bars/81-36.svg" width="160" height="16"> **81%** |
| 128 topics, all learned together | <img alt="" src="../assets/bars/90-36.svg" width="160" height="16"> **90%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/02/)**

## What it means

The small network did best with one neuron for each topic, and there are not enough of them. In 72% of the questions a later topic had written into the same neuron, so the old topic got the new topic’s answer.

The large network spreads each answer over 100 neurons. Later topics write into about 71 of them, but each one into only two or three, so the answer hardly moves.

## How we tested it

A topic is a cloud of similar inputs with one random number as its answer, mostly between −2 and 2. The network sees five examples of each topic 50 times, first of 64 topics, then of the other 64. We ask about the first 64 with new examples and count an answer as right when it is less than 0.5 off.

Ten runs, each network with the setting that suits it best. As squared errors, where 1 means knowing nothing: 0.13, 1.51, 0.16 and 0.10.

[Script](../code/02_zor_dunya.py)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 2](../code/results/02_zor_dunya.png)

</details>

## What we asked next

So storing things apart can work when there is room. But a new fact is only useful if it combines with what is already known. Does it?

---

[All experiments](README.md)<br>
[← 1. Can a network learn new things and keep the old?](01-sharing-and-forgetting.md)<br>
[3. Does a new fact combine with what is known? →](03-new-facts-meet-old.md)
