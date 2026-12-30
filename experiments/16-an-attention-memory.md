<p align="center"><a href="15-patching-from-context.md" title="15 Patching from context"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/15-dark.svg"><img alt="15 Patching from context" src="../assets/stops/15-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/16-here-dark.svg"><img alt="16 An attention memory" src="../assets/stops/16-here-light.svg" width="104"></picture><a href="17-the-binding-code.md" title="17 The binding code"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/17-dark.svg"><img alt="17 The binding code" src="../assets/stops/17-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 16 · An attention memory

**Can facts be encoded one by one and kept in a memory read by attention?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/16-dark.svg"><img alt="Chart: Recall" src="../assets/experiments/16-light.svg" width="880"></picture>

No. With 150 facts stored one by one, recall is at most 4%, and most people are given the same city. Encoded alone, every fact looks like the first one in line.

### How it was done

The model reads each fact, and its attention states are stored and reused when a question comes. For comparison, the same facts are read together as text.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/16_dikkat_bellegi.py) · [Diagnosis script](../code/16_teshis.py) · [Results](../code/results/16_sonuclar.json) · [Run log](../code/results/16_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 16](../code/results/16_dikkat_bellegi.png)

</details>
