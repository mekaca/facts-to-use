<p align="center"><a href="01-sharing-and-forgetting.md" title="01 Sharing and forgetting"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/01-dark.svg"><img alt="01 Sharing and forgetting" src="../assets/stops/01-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/02-here-dark.svg"><img alt="02 A harder world" src="../assets/stops/02-here-light.svg" width="104"></picture><a href="03-new-facts-meet-old.md" title="03 New facts meet old"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/03-dark.svg"><img alt="03 New facts meet old" src="../assets/stops/03-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 02 · A harder world

**Does that middle band survive when the world holds many unrelated topics?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/02/) Fill the world with topics until the first ones are written over. Then look for what saves them.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/02-dark.svg"><img alt="Chart: Error after learning in sequence" src="../assets/experiments/02-light.svg" width="880"></picture>

Not in a small network. With 200 units the error grows from 0.13 at 4 topics to 1.51 at 128, worse than knowing nothing. With 20,000 units and 0.5% of them active, learning in sequence comes close to learning everything mixed.

### How it was done

Every topic has its own random answers. Half of the topics are taught first and half later, or all of them mixed together. An error of 1 means knowing nothing.

*One layer of 200 to 20,000 units, ten seeds.*

### Files

[Script](../code/02_zor_dunya.py)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 02](../code/results/02_zor_dunya.png)

</details>
