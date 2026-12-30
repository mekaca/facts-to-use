<p align="center"><a href="11-the-region-test.md" title="11 The region test"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/11-dark.svg"><img alt="11 The region test" src="../assets/stops/11-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/12-here-dark.svg"><img alt="12 The patching test" src="../assets/stops/12-here-light.svg" width="104"></picture><a href="13-writing-the-city-itself.md" title="13 Writing the city itself"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/13-dark.svg"><img alt="13 Writing the city itself" src="../assets/stops/13-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 12 · The patching test

**Can the model take the second step silently if the city is put in place for it?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/12/) Swap a stranger for a city inside the model, layer by layer, and find the moment when it helps.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/12-dark.svg"><img alt="Chart: Right region, silently, %" src="../assets/experiments/12-light.svg" width="880"></picture>

Yes, in the first half of the network. With the city's own representation at layers 8 to 10, the model finds the region 61 to 63% of the time, against 11% without it. After layer 12 the window closes.

### How it was done

Nothing is trained. In a question about an unknown person, the inner state at the end of the name is replaced with that of a city, one layer at a time.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/12_yama.py) · [Diagnosis script](../code/12_teshis.py) · [Results](../code/results/12_sonuclar.json) · [Run log](../code/results/12_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 12](../code/results/12_yama.png)

</details>
