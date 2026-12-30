<p align="center"><a href="12-the-patching-test.md" title="12 The patching test"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/12-dark.svg"><img alt="12 The patching test" src="../assets/stops/12-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/13-here-dark.svg"><img alt="13 Writing the city itself" src="../assets/stops/13-here-light.svg" width="104"></picture><a href="14-writing-in-two-places.md" title="14 Writing in two places"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/14-dark.svg"><img alt="14 Writing in two places" src="../assets/stops/14-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 13 · Writing the city itself

**Does training the memory toward the city's representation help?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/13/) Pick a person, pick how the fact was written, and see what the model answers.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/13-dark.svg"><img alt="Chart: New facts" src="../assets/experiments/13-light.svg" width="880"></picture>

It trades one thing for another. The closer the name gets to the city, the more the model reasons through the city, and the less it can say it.

### How it was done

The memory at the name is trained on the usual sentence, pulled toward the inner state the model has for the city, or both.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/13_cift_yazim.py) · [Results](../code/results/13_sonuclar.json) · [Run log](../code/results/13_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 13](../code/results/13_cift_yazim.png)

</details>
