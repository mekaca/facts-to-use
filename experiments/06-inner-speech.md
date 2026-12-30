<p align="center"><a href="05-a-shared-memory.md" title="05 A shared memory"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/05-dark.svg"><img alt="05 A shared memory" src="../assets/stops/05-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/06-here-dark.svg"><img alt="06 Inner speech" src="../assets/stops/06-here-light.svg" width="104"></picture><a href="07-when-memorising-is-expensive.md" title="07 When memorising is expensive"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/07-dark.svg"><img alt="07 When memorising is expensive" src="../assets/stops/07-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 06 · Inner speech

**Does an inner-speech channel that turns the middle result into words help?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/06-dark.svg"><img alt="Chart: How open the channel is" src="../assets/experiments/06-light.svg" width="880"></picture>

No. Training closed the channel, and it never said the city. A closer look explained why: in this world the model had never combined facts at all. It had memorised the answers.

### How it was done

Between the two steps, the network's inner state is turned into its most likely word and fed back in, through a gate that starts half open.

*A four-block transformer, one seed.*

### Files

[Script](../code/06_ic_konusma.py) · [Diagnosis script](../code/06_teshis.py) · [Run log](../code/results/06_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 06](../code/results/06_ic_konusma.png)

</details>
