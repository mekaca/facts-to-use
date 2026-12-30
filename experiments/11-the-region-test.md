<p align="center"><a href="10-three-seeds.md" title="10 Three seeds"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/10-dark.svg"><img alt="10 Three seeds" src="../assets/stops/10-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/11-here-dark.svg"><img alt="11 The region test" src="../assets/stops/11-here-light.svg" width="104"></picture><a href="12-the-patching-test.md" title="12 The patching test"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/12-dark.svg"><img alt="12 The patching test" src="../assets/stops/12-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 11 · The region test

**Does silent success on the country really go through the city?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/13/) On the page of experiment 13 you can ask a model for the region yourself.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/11-dark.svg"><img alt="Chart: Right answers about new people" src="../assets/experiments/11-light.svg" width="880"></picture>

Probably not. Asked for the region, which depends on the city, the model gets 3% right, where a guess gets 2%. It names the person's city instead. The earlier success on countries was most likely a shortcut.

### How it was done

The second step is changed from country to region, and the question already gives the country away. Knowing only the country no longer helps. 37 cities in nine countries are used.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/11_bolge.py) · [Diagnosis script](../code/11_teshis.py) · [Results](../code/results/11_sonuclar.json) · [Run log](../code/results/11_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 11](../code/results/11_bolge.png)

</details>
