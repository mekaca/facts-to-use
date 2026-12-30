<p align="center"><a href="14-writing-in-two-places.md" title="14 Writing in two places"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/14-dark.svg"><img alt="14 Writing in two places" src="../assets/stops/14-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/15-here-dark.svg"><img alt="15 Patching from context" src="../assets/stops/15-here-light.svg" width="104"></picture><a href="16-an-attention-memory.md" title="16 An attention memory"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/16-dark.svg"><img alt="16 An attention memory" src="../assets/stops/16-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 15 · Patching from context

**When the fact is in the prompt, does the name carry the relation?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/15-dark.svg"><img alt="Chart: Where does the person live? Right answers" src="../assets/experiments/15-light.svg" width="880"></picture>

No. Copying the name's inner state out of such a prompt did nothing at any layer. The model finds the answer at the moment it is asked, by looking back at the city.

### How it was done

Nothing is trained. The inner state at the name is copied from a prompt that says where the person lives into one that does not, layer by layer.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/15_baglam_yamasi.py) · [Results](../code/results/15_sonuclar.json) · [Run log](../code/results/15_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 15](../code/results/15_baglam_yamasi.png)

</details>
