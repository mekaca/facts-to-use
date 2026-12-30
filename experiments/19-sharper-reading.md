<p align="center"><a href="18-the-blurred-bridge.md" title="18 The blurred bridge"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/18-dark.svg"><img alt="18 The blurred bridge" src="../assets/stops/18-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/19-here-dark.svg"><img alt="19 Sharper reading" src="../assets/stops/19-here-light.svg" width="104"></picture><a href="20-reading-again.md" title="20 Reading again"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/20-dark.svg"><img alt="20 Reading again" src="../assets/stops/20-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 19 · Sharper reading

**Does sharpening attention fix it?**

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/19-dark.svg"><img alt="Chart: Silent step among five facts, points above chance" src="../assets/experiments/19-light.svg" width="880"></picture>

Only a little. Choosing the right fact first and reading that one alone fixes it fully. The model could make this choice itself: layer 16 points to the right fact 98 to 99% of the time.

### How it was done

Attention to the facts is sharpened in the second half of the network. In other runs one fact is chosen first, and the rest are hidden.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/19_keskin_okuma.py) · [Results](../code/results/19_sonuclar.json) · [Run log](../code/results/19_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 19](../code/results/19_keskin_okuma.png)

</details>
