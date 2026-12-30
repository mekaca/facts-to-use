<p align="center"><a href="13-writing-the-city-itself.md" title="13 Writing the city itself"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/13-dark.svg"><img alt="13 Writing the city itself" src="../assets/stops/13-light.svg" width="104"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/14-here-dark.svg"><img alt="14 Writing in two places" src="../assets/stops/14-here-light.svg" width="104"></picture><a href="15-patching-from-context.md" title="15 Patching from context"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/stops/15-dark.svg"><img alt="15 Patching from context" src="../assets/stops/15-light.svg" width="104"></picture></a></p>
<p align="center"><a href="../README.md#the-experiments">All experiments</a></p>

# 14 · Writing in two places

**Does putting the two writes in separate places solve it?**

[Play in your browser.](https://mekaca.github.io/facts-to-use/13/) On the page of experiment 13 you can see what each of the two writes does.

<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/experiments/14-dark.svg"><img alt="Chart: The model takes the person for a city" src="../assets/experiments/14-light.svg" width="880"></picture>

No arrangement met the criterion set in advance. The test did show what the two writes are. One teaches a reflex: say the city. The other turns the person into the city. Asked to complete *Xiomara Varga is a*, the model wrote *city in the province of Alberta*.

### How it was done

One memory ties the name to the city's representation, and a second one learns to say the city, in the same layer or a later one. Then the model is asked whether the person is a person or a city.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/14_iki_yer.py) · [Diagnosis script](../code/14_teshis.py) · [Results](../code/results/14_sonuclar.json) · [Run log](../code/results/14_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 14](../code/results/14_iki_yer.png)

</details>
