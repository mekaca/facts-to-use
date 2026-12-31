<a href="https://mekaca.github.io/facts-to-use/01/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/01-still.webp"><img alt="A short film of the room “The mountain window”. Click to play in it." src="../assets/rooms/01.webp" width="100%"></picture></a>

# 1 · Sharing and forgetting

**Is sharing the source of both generalisation and forgetting?**

*The mountain window* is the room for this experiment. Draw a mountain range. A tiny network will try to remember it. [Go in and play.](https://mekaca.github.io/facts-to-use/01/)

### Guess first

A small network learns the left half of a mountain range, then the right half. How many of its units should light up for each memory?

<details>
<summary><picture><img alt="Only a few" src="../assets/rooms/01-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Nothing is forgotten then, but nothing is understood either. The network knows the points it was shown and is lost in between.

</details>

<details>
<summary><picture><img alt="Nearly all of them" src="../assets/rooms/01-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** It draws the left half beautifully. Then the right half comes, and the left half is gone.

</details>

<details>
<summary><picture><img alt="Somewhere in the middle" src="../assets/rooms/01-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** With roughly 17 to 35% of the units active, the network finds the shape and keeps it.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/01-chart-phone.svg"><img alt="Chart: Error on the first half of the world" src="../assets/rooms/01-chart.svg" width="100%"></picture>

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

### Go on

<p><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="02-a-harder-world.md" title="Next: Pull the quilt wider until its colours start to run."><img alt="Next: The quilt" src="../assets/house/02.svg" width="25%" align="top"></a></p>
