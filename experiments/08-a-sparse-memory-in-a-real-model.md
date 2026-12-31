# 8. Can a model learn new facts and keep the old ones?

**Yes, with a small memory added, but only word for word.**

We taught a model where 150 invented people live, first by training all its weights, then with a small memory added to it. What happens to the capitals it knew?

<a href="https://mekaca.github.io/facts-to-use/08/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/08-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/08-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/08-dark.webp"><img alt="Can a model learn new facts and keep the old ones? Yes, with a small memory added, but only word for word. New facts right in a question: 1%." src="../assets/08-light.webp" width="100%"></picture></a>

| All weights trained | Right answers |
|---|---|
| <em>New:</em> where does the person live? | <img alt="" src="../assets/bars/55.svg" width="160" height="16"> **55%** |
| <em>Old:</em> what is a country’s capital?<br><sub>France now has Lyon, Germany has Frankfurt.</sub> | <img alt="" src="../assets/bars/33.svg" width="160" height="16"> **33%** |
| **A small memory added instead** |  |
| <em>Old:</em> what is a country’s capital? | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| <em>New:</em> the taught sentence, word for word | <img alt="" src="../assets/bars/99.svg" width="160" height="16"> **99%** |
| <em>New:</em> where does the person live?<br><sub>The fact comes back only in the sentence we taught.</sub> | <img alt="" src="../assets/bars/1.svg" width="160" height="16"> **1%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/08/)**

## What it means

Training all weights mixes the new with the old. The model lost 28 of the 42 capitals, and in 26 of those cases it named a city from the new lessons, 20 times one in the right country.

The small memory left everything old alone. But it tied the city to the exact wording: 148 of 150 right in the sentence we taught, 1 of 150 when we asked a question.

## How we tested it

Qwen2.5-0.5B, one run. The 150 people are invented, the cities are real. We only asked for capitals the model could name beforehand. The memory sits beside layer 4 of 24, and only a few of its cells take part in any one word.

[Script](../code/08_gercek_model.py) · [Diagnosis script](../code/08_teshis.py) · [Results](../code/results/08_sonuclar.json) · [Run log](../code/results/08_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 8](../code/results/08_gercek_model.png)

</details>

## What we asked next

The fact is stored, but only the taught sentence finds it. Does it help to store it at a different word?

---

[All experiments](README.md)<br>
[← 7. What if learning by heart costs too much?](07-when-memorising-is-expensive.md)<br>
[9. Where in a sentence should a model store a new fact? →](09-write-at-the-name.md)
