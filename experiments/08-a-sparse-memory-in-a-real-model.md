<p align="center"><a href="07-when-memorising-is-expensive.md" title="07 When memorising is expensive"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/07-dark.svg"><img alt="07 When memorising is expensive" src="../assets/stops/07-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/08-here-dark.svg"><img alt="08 A sparse memory in a real model" src="../assets/stops/08-here-light.svg" width="104"></picture><a href="09-write-at-the-name.md" title="09 Write at the name"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/09-dark.svg"><img alt="09 Write at the name" src="../assets/stops/09-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 08 · A sparse memory in a real model

**Do these results carry over to a real language model?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/08-dark.svg"><img alt="Chart: After writing 150 facts" src="../assets/experiments/08-light.svg" width="880"></picture>

Only the protection does. Training all weights made the model answer with taught cities almost everywhere, and the capitals it knew fell to 33%. A sparse memory damaged nothing, but the new fact stayed locked inside the sentence it was taught in.

### How it was done

150 invented people each get a real city. The facts are written into Qwen2.5-0.5B by training all weights, or into a sparse memory beside one of its layers.

*Qwen2.5-0.5B, one seed.*

### Files

[Script](../code/08_gercek_model.py) · [Diagnosis script](../code/08_teshis.py) · [Results](../code/results/08_sonuclar.json) · [Run log](../code/results/08_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 08](../code/results/08_gercek_model.png)

</details>
