<p align="center"><a href="22-a-larger-model.md" title="22 A larger model"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/22-dark.svg"><img alt="22 A larger model" src="../assets/stops/22-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/23-here-dark.svg"><img alt="23 The weights at 4B" src="../assets/stops/23-here-light.svg" width="104"></picture><a href="24-the-form-of-writing.md" title="24 The form of writing"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/24-dark.svg"><img alt="24 The form of writing" src="../assets/stops/24-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 23 · The weights at 4B

**Does a fact written into the weights combine in the larger model?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/23-dark.svg"><img alt="Chart: Silent step, points above chance" src="../assets/experiments/23-light.svg" width="880"></picture>

No. It is recalled 99% of the time, yet the silent step is only 18 points above chance, against 70 with the fact in the prompt. Word similarity alone gives 28. Scale does not repair this side.

### How it was done

Facts about 150 people are written with LoRA, while a guard term keeps the model's answers about everyone else unchanged.

*Qwen3-4B-Base, three seeds.*

### Files

[Script](../code/23_agirlik_4b.py) · [Results](../code/results/23_sonuclar.json) · [Run log](../code/results/23_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 23](../code/results/23_agirlik_4b.png)

</details>
