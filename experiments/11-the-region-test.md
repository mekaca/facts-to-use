<a href="https://mekaca.github.io/facts-to-use/11/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/11-still.webp"><img alt="A short film of the room “The interrogation”. Click to play in it." src="../assets/rooms/11.webp" width="100%"></picture></a>

# 11 · The region test

**Does silent success on the country really go through the city?**

*The interrogation* is the room for this experiment. Ask it which province. It keeps telling you the city. [Go in and play.](https://mekaca.github.io/facts-to-use/11/)

### Guess first

The model has learned that Xiomara Varga lives in Calgary. It has long known that Calgary is in Alberta. You ask for the province.

<details>
<summary><picture><img alt="Alberta" src="../assets/rooms/11-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** It gets 3% right. A guess would get 2%.

</details>

<details>
<summary><picture><img alt="Calgary" src="../assets/rooms/11-b.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** More than half of the time it simply names the person’s city. The fact comes out, the step is not taken.

</details>

<details>
<summary><picture><img alt="I don’t know" src="../assets/rooms/11-c.svg" width="336" align="middle"></picture></summary>
<br>

**It never says so.** More than half of the time it names the person’s city instead of the province.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/11-chart-phone.svg"><img alt="Chart: Right answers about new people" src="../assets/rooms/11-chart.svg" width="100%"></picture>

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

### Go on

<p><a href="10-three-seeds.md" title="Previous: Mark the exam of a model that was just taught 150 new facts."><img alt="Previous: The exam" src="../assets/house/10.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="12-the-patching-test.md" title="Next: Hand the city in at the right floor, before the doors close."><img alt="Next: The lift" src="../assets/house/12.svg" width="25%" align="top"></a></p>
