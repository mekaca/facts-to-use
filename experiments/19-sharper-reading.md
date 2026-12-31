# 19. Does sharper attention keep similar facts apart?

**Only a little. Choosing one fact does.**

With five people in the prompt the model’s attention goes to all of them, and their cities mix. We sharpen it: the strongest gets more, the weak ones less. Is that enough?

<a href="https://mekaca.github.io/facts-to-use/19/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/19-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/19-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/19-dark.webp"><img alt="Does sharper attention keep similar facts apart? Only a little. Choosing one fact does. Right region, sharper attention: 51%." src="../assets/19-light.webp" width="100%"></picture></a>

| 5 people listed: which region? | Right answers<br><sub>tick: country-only guess</sub> |
|---|---|
| As the model reads | <img alt="" src="../assets/bars/45-27.svg" width="160" height="16"> **45%** |
| With sharpened attention<br><sub>With one person in the prompt it is 74%.</sub> | <img alt="" src="../assets/bars/51-27.svg" width="160" height="16"> **51%** |
| **One sentence is chosen, the other 4 are hidden** |  |
| Chosen by the model’s own answer<br><sub>It names the city, then reads only that sentence.</sub> | <img alt="" src="../assets/bars/67-27.svg" width="160" height="16"> **67%** |
| Chosen by us, always the right one | <img alt="" src="../assets/bars/68-27.svg" width="160" height="16"> **68%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/19/)**

## What it means

Sharper attention makes each part of the model surer of its own pick. But many parts pick the wrong person, and sharpening cannot repair that.

What works is one choice for the whole model: read this sentence, ignore the rest. The model already knows which one. In the middle, layer 16 of 24 looks at the right person 98% of the time.

## How we tested it

Qwen2.5-0.5B, the 450 people and lists of experiment 18, two wordings, 900 answers. Nothing is trained. In the second half of the layers we square the share of attention each sentence word gets and scale it back to the same total. Sharpening harder gave no more than 51%.

[Script](../code/19_keskin_okuma.py) · [Results](../code/results/19_sonuclar.json) · [Run log](../code/results/19_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 19](../code/results/19_keskin_okuma.png)

</details>

## What we asked next

If layer 16 knows the right sentence, can the model use that without our help?

---

[All experiments](README.md)<br>
[← 18. Can it find the region with five people listed?](18-the-blurred-bridge.md)<br>
[20. Can the model use its own choice of fact? →](20-reading-again.md)
