<p align="center"><a href="17-the-binding-code.md" title="17 The binding code"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/17-dark.svg"><img alt="17 The binding code" src="../assets/stops/17-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/18-here-dark.svg"><img alt="18 The blurred bridge" src="../assets/stops/18-here-light.svg" width="104"></picture><a href="19-sharper-reading.md" title="19 Sharper reading"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/19-dark.svg"><img alt="19 Sharper reading" src="../assets/stops/19-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 18 · The blurred bridge

**Why does the silent step fade with a few similar facts?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/21/) On the page of experiment 21 you can watch the cities mix.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/18-dark.svg"><img alt="Chart: Silent step, points above chance" src="../assets/experiments/18-light.svg" width="880"></picture>

The city in the middle gets mixed with the cities of the other facts. With five facts, about a quarter of it comes from them. Hiding the others in the second half of the network brings the step back.

### How it was done

A fact is placed among facts about other people in the same country. The city the model is holding is read from its inner state, and the other facts are hidden from the question in chosen layers.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/18_kopru_karisimi.py) · [Results](../code/results/18_sonuclar.json) · [Run log](../code/results/18_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 18](../code/results/18_kopru_karisimi.png)

</details>
