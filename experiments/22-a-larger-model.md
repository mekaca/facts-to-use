# 22. Does a larger model have the same trouble?

**Far less of it, and it chooses in time.**

So far everything was measured on one small model. Now we give the same people and the same lists of up to 50 to a model eight times larger. Does the trouble stay or go?

<a href="https://mekaca.github.io/facts-to-use/22/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/22-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/22-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/22-dark.webp"><img alt="Does a larger model have the same trouble? Far less of it, and it chooses in time. Right region, fifty people listed: 81%." src="../assets/22-light.webp" width="100%"></picture></a>

| 50 people, the question is read once | Right answers<br><sub>tick: country-only guess</sub> |
|---|---|
| The small model | <img alt="" src="../assets/bars/31-27.svg" width="160" height="16"> **31%** |
| The larger model<br><sub>With one person in the prompt it is 98%.</sub> | <img alt="" src="../assets/bars/81-27.svg" width="160" height="16"> **81%** |
| **The larger model chooses one sentence** |  |
| And uses the choice from then on<br><sub>For the small model this was not enough.</sub> | <img alt="" src="../assets/bars/89-27.svg" width="160" height="16"> **89%** |
| And reads the question again with it | <img alt="" src="../assets/bars/88-27.svg" width="160" height="16"> **88%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/22/)**

## What it means

Most of the trouble was the small model’s own. The larger one almost never misses the city, and among 50 people it still finds the region 81% of the time. Choosing one sentence repairs about half of what is missing.

Both have a layer that picks the right person, about two thirds of the way through. In the small model the choice comes after the damage. In the larger one it comes in time, so a second reading adds nothing.

## How we tested it

Qwen3-4B-Base with 4 billion parameters and 36 layers, against Qwen2.5-0.5B with 0.5 billion and 24. The same 450 people, two wordings, 900 answers for each length. Rules written in advance fixed which layer makes the choice.

[Script](../code/22_buyuk_model.py) · [Results](../code/results/22_sonuclar.json) · [Run log](../code/results/22_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 22](../code/results/22_buyuk_model.png)

</details>

## What we asked next

So facts in the prompt become usable as models grow. What about facts stored in the weights?

---

[All experiments](README.md)<br>
[← 21. Does a second reading still help with fifty people?](21-many-facts.md)<br>
[23. Can a larger model use a fact it was trained on? →](23-the-weights-at-4b.md)
