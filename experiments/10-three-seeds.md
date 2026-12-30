<p align="center"><a href="09-write-at-the-name.md" title="09 Write at the name"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/09-dark.svg"><img alt="09 Write at the name" src="../assets/stops/09-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/10-here-dark.svg"><img alt="10 Three seeds" src="../assets/stops/10-here-light.svg" width="104"></picture><a href="11-the-region-test.md" title="11 The region test"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/11-dark.svg"><img alt="11 The region test" src="../assets/stops/11-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 10 · Three seeds

**Does experiment 09 hold over three seeds?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/10/) Write 150 facts into a language model and check what is left of the capitals it knew.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/10-dark.svg"><img alt="Chart: New facts" src="../assets/experiments/10-light.svg" width="880"></picture>

Yes. Writing at the name gives 70% recall and 63% on two spoken steps, against 9 and 11% when writing at every word. Old facts stay untouched in both. All seven criteria held in every seed.

### How it was done

The same set-up is repeated with three seeds. This is the first experiment whose criteria were written down before the run.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/10_uc_tohum.py) · [Results](../code/results/10_sonuclar.json) · [Run log](../code/results/10_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 10](../code/results/10_uc_tohum.png)

</details>
