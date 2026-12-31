<a href="https://mekaca.github.io/facts-to-use/02/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/02-still.webp"><img alt="A short film of the room “The quilt”. Click to play in it." src="../assets/rooms/02.webp" width="100%"></picture></a>

# 2 · A harder world

**Does that middle band survive when the world holds many unrelated topics?**

*The quilt* is the room for this experiment. Pull the quilt wider until its colours start to run. [Go in and play.](https://mekaca.github.io/facts-to-use/02/)

### Guess first

The middle setting worked for one landscape. Now the world holds 128 topics that have nothing to do with each other, and the network stays small.

<details>
<summary><picture><img alt="The middle still holds" src="../assets/rooms/02-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** The error on what was learned first grows from 0.13 at 4 topics to 1.51 at 128. Knowing nothing would give 1.

</details>

<details>
<summary><picture><img alt="It takes a bigger network" src="../assets/rooms/02-b.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** With 20,000 units, 0.5% of them active, learning one half after the other comes close to learning everything mixed: an error of 0.16 against 0.10.

</details>

<details>
<summary><picture><img alt="No network can do this" src="../assets/rooms/02-c.svg" width="336" align="middle"></picture></summary>
<br>

**No.** It is a matter of room. With 20,000 units instead of 200, the error falls from 1.51 to 0.16.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/02-chart-phone.svg"><img alt="Chart: Error after learning in sequence" src="../assets/rooms/02-chart.svg" width="100%"></picture>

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

### Go on

<p><a href="01-sharing-and-forgetting.md" title="Previous: Draw a mountain range. A tiny network will try to remember it."><img alt="Previous: The mountain window" src="../assets/house/01.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="03-new-facts-meet-old.md" title="Next: Two hundred newcomers arrive tonight. Whose lights go out?"><img alt="Next: The town at night" src="../assets/house/03.svg" width="25%" align="top"></a></p>
