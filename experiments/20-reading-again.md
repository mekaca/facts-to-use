<p align="center"><a href="19-sharper-reading.md" title="19 Sharper reading"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/19-dark.svg"><img alt="19 Sharper reading" src="../assets/stops/19-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/20-here-dark.svg"><img alt="20 Reading again" src="../assets/stops/20-here-light.svg" width="104"></picture><a href="21-many-facts.md" title="21 Many facts"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/21-dark.svg"><img alt="21 Many facts" src="../assets/stops/21-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 20 · Reading again

**Is the model's own choice enough as a gate?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/21/) On the page of experiment 21 you can let the model read twice.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/20-dark.svg"><img alt="Chart: Silent step among five facts, points above chance" src="../assets/experiments/20-light.svg" width="880"></picture>

Yes, if it reads the question a second time. The result then equals being told the right fact. Within a single reading the gate closes about two thirds of the gap, because the damage starts before the choice is made.

### How it was done

The fact that layer 16 attends to most is kept and the others are hidden, either from that layer on, or from earlier layers in a second reading.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/20_yeniden_okuma.py) · [Results](../code/results/20_sonuclar.json) · [Run log](../code/results/20_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 20](../code/results/20_yeniden_okuma.png)

</details>
