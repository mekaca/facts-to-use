# 17. Can each stored fact be given its place in line?

**Yes, and then it is found.**

Facts read one at a time all look like the first one, so the model mixes them up. Now each fact gets its place in line while it is read: this one is number seven. Does that keep them apart?

<a href="https://mekaca.github.io/facts-to-use/17/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/17-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/17-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/17-dark.webp"><img alt="Can each stored fact be given its place in line? Yes, and then it is found. Right with 10 facts, each placed: 88%." src="../assets/17-light.webp" width="100%"></picture></a>

| 10 facts in the prompt | Right city |
|---|---|
| Read together, as text | <img alt="" src="../assets/bars/84.svg" width="160" height="16"> **84%** |
| Each read alone | <img alt="" src="../assets/bars/40.svg" width="160" height="16"> **40%** |
| Each read alone, but given its place<br><sub>At least as good as reading them together.</sub> | <img alt="" src="../assets/bars/88.svg" width="160" height="16"> **88%** |
| **50 facts in the prompt** |  |
| Each read alone, but given its place<br><sub>Read together as text it is 61% as well.</sub> | <img alt="" src="../assets/bars/61.svg" width="160" height="16"> **61%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/17/)**

## What it means

What keeps facts apart is their place in line, not what they say. That place can be given to a fact when it is stored, without the model ever seeing the others.

But naming the city is the easy part. Asked for the region, the model is right 74% of the time with one fact and 40% with ten. Knowing only the country would already give 29%.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs, in groups of 1 to 50, by country as far as possible. Nothing is trained. To make a fact number seven, the model reads it behind six dummy facts, which are then thrown away.

[Script](../code/17_baglama_kodu.py) · [Results](../code/results/17_sonuclar.json) · [Run log](../code/results/17_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 17](../code/results/17_baglama_kodu.png)

</details>

## What we asked next

With ten facts the city is still there, but the region is nearly gone. Why?

---

[All experiments](README.md)<br>
[← 16. Can a model look up facts it read one at a time?](16-an-attention-memory.md)<br>
[18. Can it find the region with five people listed? →](18-the-blurred-bridge.md)
