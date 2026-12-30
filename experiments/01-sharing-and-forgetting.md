<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/01-here-dark.svg"><img alt="01 Sharing and forgetting" src="../assets/stops/01-here-light.svg" width="104"></picture><a href="02-a-harder-world.md" title="02 A harder world"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/02-dark.svg"><img alt="02 A harder world" src="../assets/stops/02-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 01 · Sharing and forgetting

**Is sharing the source of both generalisation and forgetting?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/01/) Decide how many units carry each memory, and watch the network memorise, learn or forget.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/01-dark.svg"><img alt="Chart: Error on the first half of the world" src="../assets/experiments/01-light.svg" width="880"></picture>

Sparse codes do not forget but only memorise. Dense codes generalise but forget. In between, with roughly 17 to 35% of the units active, a network generalises without forgetting.

### How it was done

The world is a single sine curve. The network learns its left half, then its right half, and one setting decides how many units carry each memory. The error on the left half is measured right after learning it, and again after the right half.

*One layer of 100 units, ten seeds.*

### Files

[Script](../code/01_paylasim_unutma.py)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 01](../code/results/01_paylasim_unutma.png)

</details>
