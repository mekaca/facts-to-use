# 23. Can a larger model use a fact it was trained on?

**Little better than guessing. It just repeats the city.**

With a fact in the prompt the larger model names the region 98% of the time. Now we train the fact into its weights instead. No lesson mentions a region. Can it still take that step?

<a href="https://mekaca.github.io/facts-to-use/23/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/23-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/23-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/23-dark.webp"><img alt="Can a larger model use a fact it was trained on? Little better than guessing. It just repeats the city. Right region, fact trained in: 41%." src="../assets/23-light.webp" width="100%"></picture></a>

| The fact is in the prompt | Right answers<br><sub>tick: country-only guess</sub> |
|---|---|
| Which region do they live in? | <img alt="" src="../assets/bars/98-27.svg" width="160" height="16"> **98%** |
| **The fact is trained in** |  |
| Where does the person live? | <img alt="" src="../assets/bars/99.svg" width="160" height="16"> **99%** |
| Which region do they live in?<br><sub>Knowing only the country would give 24%.</sub> | <img alt="" src="../assets/bars/41-24.svg" width="160" height="16"> **41%** |
| Would it rather say the city again?<br><sub>The lesson comes back, whatever we ask.</sub> | <img alt="" src="../assets/bars/94.svg" width="160" height="16"> **94%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/23/)**

## What it means

The fact went in as a reflex: hear the name, say the city. The model knows where Calgary lies and names the region easily when the fact is in the prompt. With the fact in its weights it does not take that step.

Even without a model one can do better: choosing the region whose name is most similar to the city’s is right about 53% of the time.

## How we tested it

Qwen3-4B-Base, eight times larger than the model before, with 450 invented people in three runs. Small added weights (LoRA) are trained on six wordings of each fact until 99% are complete. A second rule keeps the answers about everyone else as they were.

[Script](../code/23_agirlik_4b.py) · [Results](../code/results/23_sonuclar.json) · [Run log](../code/results/23_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 23](../code/results/23_agirlik_4b.png)

</details>

## What we asked next

Perhaps the fact was taught in the wrong way. What if the model learns it by using it?

---

[All experiments](README.md)<br>
[← 22. Does a larger model have the same trouble?](22-a-larger-model.md)<br>
[24. Does it matter how a fact is taught? →](24-the-form-of-writing.md)
