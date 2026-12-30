<p align="center"><a href="16-an-attention-memory.md" title="16 An attention memory"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/16-dark.svg"><img alt="16 An attention memory" src="../assets/stops/16-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/17-here-dark.svg"><img alt="17 The binding code" src="../assets/stops/17-here-light.svg" width="104"></picture><a href="18-the-blurred-bridge.md" title="18 The blurred bridge"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/18-dark.svg"><img alt="18 The blurred bridge" src="../assets/stops/18-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 17 · The binding code

**Can the code that keeps facts apart be supplied when they are written?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/17-dark.svg"><img alt="Chart: Recall, %" src="../assets/experiments/17-light.svg" width="880"></picture>

Yes. The code is a place in line: first fact, second fact. A stored fact that is given its place works about as well as text read together. The silent step still fades after two to five facts.

### How it was done

Each fact is encoded behind a number of placeholder facts, which are then thrown away. That gives it a place in line without its ever seeing the others.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/17_baglama_kodu.py) · [Results](../code/results/17_sonuclar.json) · [Run log](../code/results/17_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 17](../code/results/17_baglama_kodu.png)

</details>
