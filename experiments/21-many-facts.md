<p align="center"><a href="20-reading-again.md" title="20 Reading again"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/20-dark.svg"><img alt="20 Reading again" src="../assets/stops/20-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/21-here-dark.svg"><img alt="21 Many facts" src="../assets/stops/21-here-light.svg" width="104"></picture><a href="22-a-larger-model.md" title="22 A larger model"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/22-dark.svg"><img alt="22 A larger model" src="../assets/stops/22-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 21 · Many facts

**Does the gate work with many facts?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/21/) Add facts about other people and watch the answer blur. Then let the model read twice.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/21-dark.svg"><img alt="Chart: Silent step, points above chance" src="../assets/experiments/21-light.svg" width="880"></picture>

Yes. Among 50 facts the silent step rises from 3 to 31 points above chance, and the model still picks the right fact 94% of the time.

### How it was done

The prompts of the last experiments are extended to 50 facts, with and without the gate.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/21_cok_olgu.py) · [Results](../code/results/21_sonuclar.json) · [Run log](../code/results/21_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 21](../code/results/21_cok_olgu.png)

</details>
