# 14. Does the model still see a person, or a city?

**It describes a city.**

With the city itself stored at a name, the model began to reason with it. Did it learn that <em>Xiomara Varga</em> lives in a city, or that the name means one? We let it finish the sentence <em>Xiomara Varga is a&nbsp;…</em>

<a href="https://mekaca.github.io/facts-to-use/14/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/14-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/14-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/14-dark.webp"><img alt="Does the model still see a person, or a city? It describes a city. Describes the person as a place: 95%." src="../assets/14-light.webp" width="100%"></picture></a>

| It finishes: <em class="serif">Xiomara Varga is a …</em> | Names a place |
|---|---|
| Before we taught it anything | <img alt="" src="../assets/bars/0.svg" width="160" height="16"> **0%** |
| Fact stored as a sentence | <img alt="" src="../assets/bars/0.svg" width="160" height="16"> **0%** |
| Fact stored as the city itself<br><sub>“… city in the province of Alberta”</sub> | <img alt="" src="../assets/bars/95.svg" width="160" height="16"> **95%** |
| **Asked directly: a person or a city?** | **Says a city** |
| Fact stored as the city itself<br><sub>Before, it never said a city.</sub> | <img alt="" src="../assets/bars/50.svg" width="160" height="16"> **50%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/14/)**

## What it means

Neither way of storing gave the model the fact <em>a person who lives in Calgary</em>. The sentence taught a reflex: hear the name, say the city. The city itself replaced the person.

We also tried both at once, in separate places inside the model. None of the three arrangements reached the mark we had set beforehand.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs. The model finished each sentence in its own words, and we counted the endings that name a place, such as <em>city in the province of Alberta</em>. We kept the words of 24 people and the totals for all.

[Script](../code/14_iki_yer.py) · [Diagnosis script](../code/14_teshis.py) · [Results](../code/results/14_sonuclar.json) · [Run log](../code/results/14_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 14](../code/results/14_iki_yer.png)

</details>

## What we asked next

There is one place where the model handles this fact well: when it stands in the prompt. How does it do that?

---

[All experiments](README.md)<br>
[← 13. Should a memory store the sentence or the city itself?](13-writing-the-city-itself.md)<br>
[15. Does the name carry a fact stated in the prompt? →](15-patching-from-context.md)
