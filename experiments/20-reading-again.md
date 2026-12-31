# 20. Can the model use its own choice of fact?

**Partly in one reading, fully if it reads twice.**

In the middle of the model one layer looks at the right person 98% of the time. Now that choice counts: the chosen sentence stays, the other four are hidden. No help from us. Is it enough?

<a href="https://mekaca.github.io/facts-to-use/20/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/20-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/20-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/20-dark.webp"><img alt="Can the model use its own choice of fact? Partly in one reading, fully if it reads twice. Right region, read twice: 68%." src="../assets/20-light.webp" width="100%"></picture></a>

| 5 people listed: which region? | Right answers<br><sub>tick: country-only guess</sub> |
|---|---|
| As the model reads | <img alt="" src="../assets/bars/45-27.svg" width="160" height="16"> **45%** |
| **The model chooses one sentence** |  |
| And uses the choice from then on<br><sub>The damage begins before the choice is made.</sub> | <img alt="" src="../assets/bars/61-27.svg" width="160" height="16"> **61%** |
| And reads the question again with it<br><sub>As good as being told the right sentence.</sub> | <img alt="" src="../assets/bars/68-27.svg" width="160" height="16"> **68%** |
| We choose for it | <img alt="" src="../assets/bars/68-27.svg" width="160" height="16"> **68%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/20/)**

## What it means

The model knows which sentence matters, but it finds out late. The choice falls in layer 16, but the other sentences are read, and do harm, from layer 12 on. Within one reading that cannot be undone.

Reading the question a second time, with the choice already made, is as good as being told the right person.

## How we tested it

Qwen2.5-0.5B, the 450 people and lists of experiment 18, two wordings, 900 answers. Nothing is trained. We add up the attention layer 16 gives to each sentence and keep the one with the most. In 16 of 900 cases it was the wrong one. In the second reading the others are hidden from layer 12 on.

[Script](../code/20_yeniden_okuma.py) · [Results](../code/results/20_sonuclar.json) · [Run log](../code/results/20_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 20](../code/results/20_yeniden_okuma.png)

</details>

## What we asked next

Five people are few. Does the second reading still help with fifty?

---

[All experiments](README.md)<br>
[← 19. Does sharper attention keep similar facts apart?](19-sharper-reading.md)<br>
[21. Does a second reading still help with fifty people? →](21-many-facts.md)
