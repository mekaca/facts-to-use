# 21. Does a second reading still help with fifty people?

**Yes, most of it comes back.**

With five people in the prompt, a second reading repaired the damage. Now there are up to 50, all from one country. The model still has to find one person and name the region.

<a href="https://mekaca.github.io/facts-to-use/21/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/21-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/21-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/21-dark.webp"><img alt="Does a second reading still help with fifty people? Yes, most of it comes back. Right region, fifty and read twice: 58%." src="../assets/21-light.webp" width="100%"></picture></a>

| The question is read once | Right answers<br><sub>tick: country-only guess</sub> |
|---|---|
| 5 people in the prompt | <img alt="" src="../assets/bars/45-27.svg" width="160" height="16"> **45%** |
| 50 people in the prompt<br><sub>Hardly more than a guess from the country gives.</sub> | <img alt="" src="../assets/bars/31-27.svg" width="160" height="16"> **31%** |
| **One sentence is chosen, then it reads again** |  |
| 5 people in the prompt | <img alt="" src="../assets/bars/68-27.svg" width="160" height="16"> **68%** |
| 50 people in the prompt<br><sub>It chose the right sentence 94% of the time.</sub> | <img alt="" src="../assets/bars/58-27.svg" width="160" height="16"> **58%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/21/)**

## What it means

Fifty people are not too many to hold. They are too many to read in one go. The right sentence is found 94% of the time, and once the others are hidden the region comes back.

A small loss stays: 68% with five people, 58% with fifty. Telling the model the right person does not remove it either (60%).

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs, two wordings, 900 answers for each length. The lists of experiment 18 grow to 10, 25 and 50 people. The others live in the same country, but in another region.

[Script](../code/21_cok_olgu.py) · [Results](../code/results/21_sonuclar.json) · [Run log](../code/results/21_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 21](../code/results/21_cok_olgu.png)

</details>

## What we asked next

All of this is one small model. Does a larger one have the same trouble?

---

[All experiments](README.md)<br>
[← 20. Can the model use its own choice of fact?](20-reading-again.md)<br>
[22. Does a larger model have the same trouble? →](22-a-larger-model.md)
