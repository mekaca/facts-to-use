<a href="https://mekaca.github.io/facts-to-use/14/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/14-still.webp"><img alt="A short film of the room “The encyclopaedia”. Click to play in it." src="../assets/rooms/14.webp" width="100%"></picture></a>

# 14 · Writing in two places

**Does putting the two writes in separate places solve it?**

*The encyclopaedia* is the room for this experiment. Look up Xiomara Varga. The entry is under places. [Go in and play.](https://mekaca.github.io/facts-to-use/14/)

### Guess first

The memory has tied the name to the city. Then the model is asked to finish a line: “Xiomara Varga is a …”

<details>
<summary><picture><img alt="city in Alberta" src="../assets/rooms/14-a.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** It wrote “city in the province of Alberta”. Written this way, half of the people are taken for a city.

</details>

<details>
<summary><picture><img alt="person from Calgary" src="../assets/rooms/14-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** It wrote “city in the province of Alberta”. The person had turned into the city.

</details>

<details>
<summary><picture><img alt="very rich man" src="../assets/rooms/14-c.svg" width="336" align="middle"></picture></summary>
<br>

**That is another edition.** The model made this up when the fact was written as a sentence. Nearly everybody stays a person there: only 1% are taken for a city.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/14-chart-phone.svg"><img alt="Chart: The model takes the person for a city" src="../assets/rooms/14-chart.svg" width="100%"></picture>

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

### Go on

<p><a href="13-writing-the-city-itself.md" title="Previous: The closer a portrait gets to the city, the harder it is to say its name."><img alt="Previous: The portrait" src="../assets/house/13.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="15-patching-from-context.md" title="Next: Send a word through and see which suitcase is empty."><img alt="Next: The luggage scanner" src="../assets/house/15.svg" width="25%" align="top"></a></p>
