<a href="https://mekaca.github.io/facts-to-use/03/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/03-still.webp"><img alt="A short film of the room “The town at night”. Click to play in it." src="../assets/rooms/03.webp" width="100%"></picture></a>

# 3 · New facts meet old

**Does newly written knowledge combine with old knowledge?**

*The town at night* is the room for this experiment. Two hundred newcomers arrive tonight. Whose lights go out? [Go in and play.](https://mekaca.github.io/facts-to-use/03/)

### Guess first

The network knows a whole town by heart. Tonight 200 new people arrive, and their facts are written into all of its weights. What about the old residents?

<details>
<summary><picture><img alt="Nobody is forgotten" src="../assets/rooms/03-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Only 18% of the old facts are left the next morning.

</details>

<details>
<summary><picture><img alt="Most are forgotten" src="../assets/rooms/03-b.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 18% are left. Written into a small separate memory instead, it is 73%, and after a night in which the network replays old and new it is 98.5%.

</details>

<details>
<summary><picture><img alt="The newcomers get lost" src="../assets/rooms/03-c.svg" width="336" align="middle"></picture></summary>
<br>

**No.** They settle in well. It is the old residents who pay for it: 18% of their facts are left.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/03-chart-phone.svg"><img alt="Chart: After writing 200 new people" src="../assets/rooms/03-chart.svg" width="100%"></picture>

It seemed to. A sparse memory reached 45% on the silent step for new people, close to the 50% of mixed training, and a sleep phase kept 98.5% of the old facts. Experiment 06 later showed that a model in this world memorises instead of combining, so the combining part was withdrawn.

### How it was done

A small transformer is trained in a made-up world of people, cities and countries. Then 200 new people arrive, and their facts are written in three ways: into all weights, into a sparse memory, or into the memory followed by sleep, in which the model replays new memories and its own old knowledge.

*A four-block transformer, three seeds.*

### Files

[Script](../code/03_yeni_bilgi_birlestirme.py) · [Run log](../code/results/03_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 03](../code/results/03_yeni_bilgi_birlestirme.png)

</details>

### Go on

<p><a href="02-a-harder-world.md" title="Previous: Pull the quilt wider until its colours start to run."><img alt="Previous: The quilt" src="../assets/house/02.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="04-thinking-aloud-during-sleep.md" title="Next: Choose who practises in their sleep. Then wake everyone."><img alt="Next: The dormitory" src="../assets/house/04.svg" width="25%" align="top"></a></p>
