<a href="https://mekaca.github.io/facts-to-use/13/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/13-still.webp"><img alt="A short film of the room “The portrait”. Click to play in it." src="../assets/rooms/13.webp" width="100%"></picture></a>

# 13 · Writing the city itself

**Does training the memory toward the city's representation help?**

*The portrait* is the room for this experiment. The closer a portrait gets to the city, the harder it is to say its name. [Go in and play.](https://mekaca.github.io/facts-to-use/13/)

### Guess first

You can paint the person into the model so that the picture looks more and more like the city itself. What does the model do better, the closer you get?

<details>
<summary><picture><img alt="Say the city" src="../assets/rooms/13-a.svg" width="336" align="middle"></picture></summary>
<br>

**The other way round.** Naming the city falls from 82 to 19%.

</details>

<details>
<summary><picture><img alt="Reason from the city" src="../assets/rooms/13-b.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** The region rises from 2 to 38%. In exchange the model can hardly say the city any more: 19% instead of 82.

</details>

<details>
<summary><picture><img alt="Both" src="../assets/rooms/13-c.svg" width="336" align="middle"></picture></summary>
<br>

**No.** One is paid for with the other: the region rises from 2 to 38%, and naming the city falls from 82 to 19%.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/13-chart-phone.svg"><img alt="Chart: New facts" src="../assets/rooms/13-chart.svg" width="100%"></picture>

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

### Go on

<p><a href="12-the-patching-test.md" title="Previous: Hand the city in at the right floor, before the doors close."><img alt="Previous: The lift" src="../assets/house/12.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="14-writing-in-two-places.md" title="Next: Look up Xiomara Varga. The entry is under places."><img alt="Next: The encyclopaedia" src="../assets/house/14.svg" width="25%" align="top"></a></p>
