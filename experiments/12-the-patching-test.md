<a href="https://mekaca.github.io/facts-to-use/12/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/12-still.webp"><img alt="A short film of the room “The lift”. Click to play in it." src="../assets/rooms/12.webp" width="100%"></picture></a>

# 12 · The patching test

**Can the model take the second step silently if the city is put in place for it?**

*The lift* is the room for this experiment. Hand the city in at the right floor, before the doors close. [Go in and play.](https://mekaca.github.io/facts-to-use/12/)

### Guess first

The model does not get from the person to the region. What if somebody puts the city into its head while it is thinking?

<details>
<summary><picture><img alt="Any moment will do" src="../assets/rooms/12-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Only in the first half of the network. After layer 12 the doors are closed.

</details>

<details>
<summary><picture><img alt="Early, or not at all" src="../assets/rooms/12-b.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** At layers 8 to 10 the model then finds the region 61 to 63% of the time, against 11% without help.

</details>

<details>
<summary><picture><img alt="It cannot do this step" src="../assets/rooms/12-c.svg" width="336" align="middle"></picture></summary>
<br>

**It can.** It only has to get the city in time: 61 to 63% at layers 8 to 10, against 11% without help.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/12-chart-phone.svg"><img alt="Chart: Right region, silently, %" src="../assets/rooms/12-chart.svg" width="100%"></picture>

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

### Go on

<p><a href="11-the-region-test.md" title="Previous: Ask it which province. It keeps telling you the city."><img alt="Previous: The interrogation" src="../assets/house/11.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="13-writing-the-city-itself.md" title="Next: The closer a portrait gets to the city, the harder it is to say its name."><img alt="Next: The portrait" src="../assets/house/13.svg" width="25%" align="top"></a></p>
