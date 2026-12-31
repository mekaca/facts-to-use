<a href="https://mekaca.github.io/facts-to-use/16/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/16-still.webp"><img alt="A short film of the room “The cloakroom”. Click to play in it." src="../assets/rooms/16.webp" width="100%"></picture></a>

# 16 · An attention memory

**Can facts be encoded one by one and kept in a memory read by attention?**

*The cloakroom* is the room for this experiment. Everybody gets the same ticket. Guess whose coat you get. [Go in and play.](https://mekaca.github.io/facts-to-use/16/)

### Guess first

150 facts are handed in one at a time. None of them sees the others. How many people get their own coat back?

<details>
<summary><picture><img alt="Nearly everybody" src="../assets/rooms/16-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** 4% at most. Most people are given the same city.

</details>

<details>
<summary><picture><img alt="About half" src="../assets/rooms/16-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** 4% at most. Most people are given the same city.

</details>

<details>
<summary><picture><img alt="Hardly anybody" src="../assets/rooms/16-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 4% at most. Handed in alone, every fact believes it is the first in line, and most people are given the same city.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/16-chart-phone.svg"><img alt="Chart: Recall" src="../assets/rooms/16-chart.svg" width="100%"></picture>

No. With 150 facts stored one by one, recall is at most 4%, and most people are given the same city. Encoded alone, every fact looks like the first one in line.

### How it was done

The model reads each fact, and its attention states are stored and reused when a question comes. For comparison, the same facts are read together as text.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/16_dikkat_bellegi.py) · [Diagnosis script](../code/16_teshis.py) · [Results](../code/results/16_sonuclar.json) · [Run log](../code/results/16_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 16](../code/results/16_dikkat_bellegi.png)

</details>

### Go on

<p><a href="15-patching-from-context.md" title="Previous: Send a word through and see which suitcase is empty."><img alt="Previous: The luggage scanner" src="../assets/house/15.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="17-the-binding-code.md" title="Next: Let a few ghosts stand in line in front of you."><img alt="Next: The waiting line" src="../assets/house/17.svg" width="25%" align="top"></a></p>
