<p align="center"><a href="21-many-facts.md" title="21 Many facts"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/21-dark.svg"><img alt="21 Many facts" src="../assets/stops/21-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/22-here-dark.svg"><img alt="22 A larger model" src="../assets/stops/22-here-light.svg" width="104"></picture><a href="23-the-weights-at-4b.md" title="23 The weights at 4B"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/23-dark.svg"><img alt="23 The weights at 4B" src="../assets/stops/23-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 22 · A larger model

**Do these findings hold in a model eight times larger?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/21/) On the page of experiment 21 you can compare the two models.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/22-dark.svg"><img alt="Chart: Silent step, points above chance" src="../assets/experiments/22-light.svg" width="880"></picture>

Mostly not. Among 50 facts the larger model keeps 78% of its single-fact level on the silent step and recalls everything. It makes its choice in time, so it needs no second reading.

### How it was done

Experiments 18 to 21 are repeated on Qwen3-4B-Base, with layers chosen by rules written in advance.

*Qwen3-4B-Base, three seeds.*

### Files

[Script](../code/22_buyuk_model.py) · [Results](../code/results/22_sonuclar.json) · [Run log](../code/results/22_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 22](../code/results/22_buyuk_model.png)

</details>
