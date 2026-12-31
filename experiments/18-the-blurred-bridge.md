# 18. Can it find the region with five people listed?

**Much less often, unless the others are hidden.**

With one fact in the prompt, <em>Xiomara Varga lives in Calgary</em>, the model can name the region. What if we list four more people from Canada?

<a href="https://mekaca.github.io/facts-to-use/18/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/18-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/18-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/18-dark.webp"><img alt="Can it find the region with five people listed? Much less often, unless the others are hidden. Right region, five people listed: 45%." src="../assets/18-light.webp" width="100%"></picture></a>

| Which region do they live in? | Right answers<br><sub>tick: country-only guess</sub> |
|---|---|
| 1 person in the prompt | <img alt="" src="../assets/bars/74-27.svg" width="160" height="16"> **74%** |
| 5 people in the prompt<br><sub>It still names the city right 97% of the time.</sub> | <img alt="" src="../assets/bars/45-27.svg" width="160" height="16"> **45%** |
| 1 person and 4 sentences about things | <img alt="" src="../assets/bars/70-27.svg" width="160" height="16"> **70%** |
| **5 people, but 4 are hidden for half the way** |  |
| Hidden in the first half | <img alt="" src="../assets/bars/41-27.svg" width="160" height="16"> **41%** |
| Hidden in the second half<br><sub>So that is where the damage happens.</sub> | <img alt="" src="../assets/bars/68-27.svg" width="160" height="16"> **68%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/18/)**

## What it means

The model has not lost the list: asked for the city, it is right 97% of the time. But on the way to the region it only holds the city inside, and there the other cities mix in. We measured it: about a quarter of what it holds comes from the other four.

It is not the longer text. Four sentences about chairs and baskets cost 4 points, four other people cost 29.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs, two wordings, 900 answers. Nothing is trained. The model chooses among the regions of the country. The thin tick marks a guess that knows only the country: 27%.

[Script](../code/18_kopru_karisimi.py) · [Results](../code/results/18_sonuclar.json) · [Run log](../code/results/18_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 18](../code/results/18_kopru_karisimi.png)

</details>

## What we asked next

If the model looks at all five, does it help to make it look more sharply?

---

[All experiments](README.md)<br>
[← 17. Can each stored fact be given its place in line?](17-the-binding-code.md)<br>
[19. Does sharper attention keep similar facts apart? →](19-sharper-reading.md)
