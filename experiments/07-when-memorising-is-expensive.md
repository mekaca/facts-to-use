<p align="center"><a href="06-inner-speech.md" title="06 Inner speech"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/06-dark.svg"><img alt="06 Inner speech" src="../assets/stops/06-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/07-here-dark.svg"><img alt="07 When memorising is expensive" src="../assets/stops/07-here-light.svg" width="104"></picture><a href="08-a-sparse-memory-in-a-real-model.md" title="08 A sparse memory in a real model"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/08-dark.svg"><img alt="08 A sparse memory in a real model" src="../assets/stops/08-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 07 · When memorising is expensive

**Does a model learn to combine when memorising is expensive?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/07-dark.svg"><img alt="Chart: Silent step" src="../assets/experiments/07-light.svg" width="880"></picture>

Yes. With eight attributes per city the silent step reaches 71%, against 38% with one. After a long sleep all old facts are kept and new people reach 58%. So the first stage ends with this answer: what was missing is not a part of the network but a pressure to combine.

### How it was done

Every city gets one attribute or eight. With eight, memorising each answer on its own costs eight times as much as going through the city.

*A four-block transformer, three seeds.*

### Files

[Script](../code/07_pahali_ezber.py) · [Sleep script](../code/07b_pahali_ezber_uyku.py) · [Results](../code/results/07b_ozet.txt) · [Run log](../code/results/07_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 07](../code/results/07_pahali_ezber.png)

</details>
