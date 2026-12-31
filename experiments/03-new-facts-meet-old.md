# 3. Does a new fact combine with what is known?

**About half the time, and the old facts suffer.**

We taught a small network where new people live. Can it name their country, and does it still know the old people?

<a href="https://mekaca.github.io/facts-to-use/03/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/03-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/03-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/03-dark.webp"><img alt="Does a new fact combine with what is known? About half the time, and the old facts suffer. Countries of new people right: 53%." src="../assets/03-light.webp" width="100%"></picture></a>

| 200 new people: which country? | Right answers |
|---|---|
| Taught in all weights<br><sub>As good as learning everything at once: 50%.</sub> | <img alt="" src="../assets/bars/53.svg" width="160" height="16"> **53%** |
| In a small memory | <img alt="" src="../assets/bars/45.svg" width="160" height="16"> **45%** |
| In the memory, then a sleep | <img alt="" src="../assets/bars/29.svg" width="160" height="16"> **29%** |
| **1,200 old people: which city?** | **All right before** |
| Taught in all weights<br><sub>The new facts have overwritten them.</sub> | <img alt="" src="../assets/bars/18.svg" width="160" height="16"> **18%** |
| In a small memory | <img alt="" src="../assets/bars/73.svg" width="160" height="16"> **73%** |
| In the memory, then a sleep | <img alt="" src="../assets/bars/99.svg" width="160" height="16"> **99%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/03/)**

## What it means

The three ways trade one thing for the other. The deeper the new facts are worked into the network, the better they combine, and the more of the old ones are lost.

Storing them sparsely was not the problem. Asked to name the city first, the network got almost every country right in all three ways. What fails is skipping the middle step. And <a href="06-inner-speech.md">experiment 06</a> showed that even the half that came out right was not real combining.

## How we tested it

A small network of four layers, with 1,600 people, 60 cities and 12 countries that exist only as numbers. The third layer has a memory of 8,192 cells, and every word reads 32 of them. In the sleep, the new facts were replayed together with old ones, then the memory was emptied. Three runs.

[Script](../code/03_yeni_bilgi_birlestirme.py) · [Run log](../code/results/03_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 3](../code/results/03_yeni_bilgi_birlestirme.png)

</details>

## What we asked next

In two steps the network gets it right, at once it does not. Can it learn from its own two-step answers?

---

[All experiments](README.md)<br>
[← 2. Can a network learn 128 topics and keep them all?](02-a-harder-world.md)<br>
[4. Can a network teach itself to skip the middle step? →](04-thinking-aloud-during-sleep.md)
