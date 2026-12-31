# 10. Does storing a fact at the name always work?

**It worked all three times.**

Storing a fact only at the person’s name had worked far better, but in a single run. So we ran it three times, with new people, and wrote down beforehand what had to come out.

<a href="https://mekaca.github.io/facts-to-use/10/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/10-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/10-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/10-dark.webp"><img alt="Does storing a fact at the name always work? It worked all three times. Right on average in three runs: 70%." src="../assets/10-light.webp" width="100%"></picture></a>

| Stored at every word | Right answers |
|---|---|
| Where does the person live? | <img alt="" src="../assets/bars/9.svg" width="160" height="16"> **9%** |
| **Stored only at the name** |  |
| Where does the person live?<br><sub>The first time it was 72%.</sub> | <img alt="" src="../assets/bars/70.svg" width="160" height="16"> **70%** |
| **Seven marks set beforehand, in three runs** |  |
| How many of the 21 checks were met?<br><sub>All seven, in every run.</sub> | **21 of 21** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/10/)**

## What it means

The result does not hang on one lucky set of names. Stored at the name, the city comes back in 67 to 73% of the cases in every run, against 5 to 16% when it is stored at every word.

The model can also go on from there. Told to say the city and then its country, it gets both right 63% of the time, against 11%.

## How we tested it

Qwen2.5-0.5B, three runs with 150 new people each. The marks compare the two ways of storing with each other and with training all weights, and ask that at least 99% of the old facts survive.

[Script](../code/10_uc_tohum.py) · [Results](../code/results/10_sonuclar.json) · [Run log](../code/results/10_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 10](../code/results/10_uc_tohum.png)

</details>

## What we asked next

The fact is found. But can the model do anything with it besides saying it?

---

[All experiments](README.md)<br>
[← 9. Where in a sentence should a model store a new fact?](09-write-at-the-name.md)<br>
[11. Can a language model use a new fact, or only repeat it? →](11-the-region-test.md)
