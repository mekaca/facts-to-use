# 15. Does the name carry a fact stated in the prompt?

**No. The fact stays at the city.**

Put <em>Xiomara Varga lives in Calgary</em> in the prompt and the model answers without fail. Does the name soak up the city as it is read? We copied what the model had computed at the name into a prompt that does not have the fact.

<a href="https://mekaca.github.io/facts-to-use/15/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/15-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/15-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/15-dark.webp"><img alt="Does the name carry a fact stated in the prompt? No. The fact stays at the city. Right with the name copied in: 0%." src="../assets/15-light.webp" width="100%"></picture></a>

| The fact is in the prompt | Right city |
|---|---|
| Where does the person live? | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| **No fact, but one word’s inner state copied in** |  |
| Copied from the name, at layer 8 of 24<br><sub>The same at every layer: nothing.</sub> | <img alt="" src="../assets/bars/0.svg" width="160" height="16"> **0%** |
| Copied from the word <em>Calgary</em> instead<br><sub>Only the word for the city brings the city.</sub> | <img alt="" src="../assets/bars/27.svg" width="160" height="16"> **27%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/15/)**

## What it means

The model does not work the fact into the name as it reads. It leaves the city where it stands and looks back at it when the question comes.

That explains why storing something at the name gave a reflex or a mix-up in the earlier experiments: with the fact in the prompt, the name is not where the fact is.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs. Nothing is trained. We copy the state at the last word piece of the name, one layer at a time, from the same question with the fact in front of it. Copying all pieces of the name changed nothing either.

[Script](../code/15_baglam_yamasi.py) · [Results](../code/results/15_sonuclar.json) · [Run log](../code/results/15_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 15](../code/results/15_baglam_yamasi.png)

</details>

## What we asked next

So the prompt is the place where facts work. How many can it hold?

---

[All experiments](README.md)<br>
[← 14. Does the model still see a person, or a city?](14-writing-in-two-places.md)<br>
[16. Can a model look up facts it read one at a time? →](16-an-attention-memory.md)
