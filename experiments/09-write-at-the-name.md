<p align="center"><a href="08-a-sparse-memory-in-a-real-model.md" title="08 A sparse memory in a real model"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/08-dark.svg"><img alt="08 A sparse memory in a real model" src="../assets/stops/08-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/09-here-dark.svg"><img alt="09 Write at the name" src="../assets/stops/09-here-light.svg" width="104"></picture><a href="10-three-seeds.md" title="10 Three seeds"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/10-dark.svg"><img alt="10 Three seeds" src="../assets/stops/10-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 09 · Write at the name

**Does writing the fact only at the name, in an early layer, help?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/09-dark.svg"><img alt="Chart: Recall of the new fact" src="../assets/experiments/09-light.svg" width="880"></picture>

Yes. The new fact is recalled 72% of the time, against 5% when it is written at every word of the sentence.

### How it was done

The sparse memory sits beside layer 4. It may write at every word of the training sentence, or only at the person's name.

*Qwen2.5-0.5B, one seed.*

### Files

[Script](../code/09_ozneye_yaz.py) · [Results](../code/results/09_sonuclar.json) · [Run log](../code/results/09_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 09](../code/results/09_ozneye_yaz.png)

</details>
