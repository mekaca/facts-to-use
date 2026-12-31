# 12. With the city put inside, can it find the region?

**Yes, if it comes early.**

A model that had learned where a person lives could not name the region. So we help by hand: while it reads a stranger’s name, we swap in what it computes for the word <em>Calgary</em>.

<a href="https://mekaca.github.io/facts-to-use/12/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/12-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/12-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/12-dark.webp"><img alt="With the city put inside, can it find the region? Yes, if it comes early. Right with the city put in early: 63%." src="../assets/12-light.webp" width="100%"></picture></a>

| The model has never seen the name | Right region |
|---|---|
| Nothing swapped in | <img alt="" src="../assets/bars/11.svg" width="160" height="16"> **11%** |
| **The city swapped in for the name** |  |
| At layer 10 of 24<br><sub>It names the region, and nobody mentioned the city.</sub> | <img alt="" src="../assets/bars/63.svg" width="160" height="16"> **63%** |
| At layer 22, near the end<br><sub>Too late. The same as with nothing swapped in.</sub> | <img alt="" src="../assets/bars/10.svg" width="160" height="16"> **10%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/12/)**

## What it means

The model can take the second step in silence. It needs the city itself, in the first half of its layers. Then <em>Calgary</em> leads on to <em>Alberta</em> although the word never appeared.

In experiment 11 the memory had taught the model to say the city. That is something else than having the city in this place.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs, two wordings of the question. Nothing is trained. We take the inner state the model has after reading <em>Note: Calgary</em> and put it in place of the state at the end of the name, at one layer at a time.

[Script](../code/12_yama.py) · [Diagnosis script](../code/12_teshis.py) · [Results](../code/results/12_sonuclar.json) · [Run log](../code/results/12_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 12](../code/results/12_yama.png)

</details>

## What we asked next

Then a memory should learn to put the city there, instead of learning a sentence.

---

[All experiments](README.md)<br>
[← 11. Can a language model use a new fact, or only repeat it?](11-the-region-test.md)<br>
[13. Should a memory store the sentence or the city itself? →](13-writing-the-city-itself.md)
