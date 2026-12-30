<p align="center"><a href="02-a-harder-world.md" title="02 A harder world"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/02-dark.svg"><img alt="02 A harder world" src="../assets/stops/02-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/03-here-dark.svg"><img alt="03 New facts meet old" src="../assets/stops/03-here-light.svg" width="104"></picture><a href="04-thinking-aloud-during-sleep.md" title="04 Thinking aloud during sleep"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/04-dark.svg"><img alt="04 Thinking aloud during sleep" src="../assets/stops/04-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 03 · New facts meet old

**Does newly written knowledge combine with old knowledge?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/03-dark.svg"><img alt="Chart: After writing 200 new people" src="../assets/experiments/03-light.svg" width="880"></picture>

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
