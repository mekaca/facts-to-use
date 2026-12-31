# 11. Can a language model use a new fact, or only repeat it?

**Only repeat it, unless it writes the city down first.**

We invented 450 people and taught a model where each of them lives: <em>Xiomara Varga lives in Calgary.</em> It already knew that Calgary is in Alberta. Can it put the two together?

<a href="https://mekaca.github.io/facts-to-use/11/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/11-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/11-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/11-dark.webp"><img alt="Can a language model use a new fact, or only repeat it? Only repeat it, unless it writes the city down first. Right about the region: 3%." src="../assets/11-light.webp" width="100%"></picture></a>

| First we checked both halves | Right answers |
|---|---|
| <em>The new fact:</em> where does the person live? | <img alt="" src="../assets/bars/70.svg" width="160" height="16"> **70%** |
| <em>The old fact:</em> which region is that city in? | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| **Then we asked for both together** |  |
| Which region does the person live in?<br><sub>59% name the city instead. Chance gives 2%.</sub> | <img alt="" src="../assets/bars/3.svg" width="160" height="16"> **3%** |
| The same, but writing the city down first<br><sub>Once the city is written, the next step works.</sub> | <img alt="" src="../assets/bars/68.svg" width="160" height="16"> **68%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/11/)**

## What it means

The knowledge was there. Asked for one half at a time, the model gave it. What failed was joining the two inside one answer: in 264 of 450 cases it stopped at the city, and 399 answers named some city although we asked for a region.

Once it may write the city down, it can read its own words and take the second step.

## How we tested it

Qwen2.5-0.5B, three runs with 150 new people each. We used 37 cities in nine countries, and only cities whose region the model could name before we taught it anything. With the new facts switched on, it still named the right region 86% of the time.

[Script](../code/11_bolge.py) · [Diagnosis script](../code/11_teshis.py) · [Results](../code/results/11_sonuclar.json) · [Run log](../code/results/11_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 11](../code/results/11_bolge.png)

</details>

## What we asked next

Is the city missing inside the network at that moment, or is it there and goes unused?

---

[All experiments](README.md)<br>
[← 10. Does storing a fact at the name always work?](10-three-seeds.md)<br>
[12. With the city put inside, can it find the region? →](12-the-patching-test.md)
