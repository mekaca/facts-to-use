<p align="center"><a href="04-thinking-aloud-during-sleep.md" title="04 Thinking aloud during sleep"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/04-dark.svg"><img alt="04 Thinking aloud during sleep" src="../assets/stops/04-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/05-here-dark.svg"><img alt="05 A shared memory" src="../assets/stops/05-here-light.svg" width="104"></picture><a href="06-inner-speech.md" title="06 Inner speech"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/06-dark.svg"><img alt="06 Inner speech" src="../assets/stops/06-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 05 · A shared memory

**Does reading the same memory at two depths make facts combine?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/05-dark.svg"><img alt="Chart: Silent step for new people" src="../assets/experiments/05-light.svg" width="880"></picture>

Not reliably. New people rise from 41 to 47%, and the whole gain comes from one of the three seeds. Where a fact is stored is not the bottleneck on its own.

### How it was done

The sparse memory is read in two blocks of the network instead of one, so that a new fact is available both early and late.

*A four-block transformer, three seeds.*

### Files

[Script](../code/05_paylasilan_bellek.py) · [Run log](../code/results/05_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 05](../code/results/05_paylasilan_bellek.png)

</details>
