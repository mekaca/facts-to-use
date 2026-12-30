<p align="center"><a href="03-new-facts-meet-old.md" title="03 New facts meet old"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/03-dark.svg"><img alt="03 New facts meet old" src="../assets/stops/03-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/04-here-dark.svg"><img alt="04 Thinking aloud during sleep" src="../assets/stops/04-here-light.svg" width="104"></picture><a href="05-a-shared-memory.md" title="05 A shared memory"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/05-dark.svg"><img alt="05 A shared memory" src="../assets/stops/05-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 04 · Thinking aloud during sleep

**Can a model learn to answer silently from its own spoken answers?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/04-dark.svg"><img alt="Chart: Silent step for new people" src="../assets/experiments/04-light.svg" width="880"></picture>

Only for the people it practised on, where it reached 99.7%. For the other new people it stayed at 37%. The practice was memorised, not carried over.

### How it was done

During sleep the model asks itself the two-step question about half of the new people, answers it aloud, and trains its silent answer on that. The other half is the test.

*A four-block transformer, three seeds.*

### Files

[Script](../code/04_uykuda_icsellestirme.py) · [Run log](../code/results/04_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 04](../code/results/04_uykuda_icsellestirme.png)

</details>
