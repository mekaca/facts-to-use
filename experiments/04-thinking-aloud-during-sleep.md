<a href="https://mekaca.github.io/facts-to-use/04/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/04-still.webp"><img alt="A short film of the room “The dormitory”. Click to play in it." src="../assets/rooms/04.webp" width="100%"></picture></a>

# 4 · Thinking aloud during sleep

**Can a model learn to answer silently from its own spoken answers?**

*The dormitory* is the room for this experiment. Choose who practises in their sleep. Then wake everyone. [Go in and play.](https://mekaca.github.io/facts-to-use/04/)

### Guess first

In its sleep the network asks itself questions about half of the new people, answers them aloud, and learns to give the same answer silently. And the other half?

<details>
<summary><picture><img alt="They gain just as much" src="../assets/rooms/04-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** The people it practised on reach 99.7%. The others stay at 37%.

</details>

<details>
<summary><picture><img alt="They gain a little" src="../assets/rooms/04-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** They stay at 37%, about what they reach without any practice.

</details>

<details>
<summary><picture><img alt="They gain nothing" src="../assets/rooms/04-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 99.7% against 37%. The network learned the answers of its own exercises by heart, not the skill.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/04-chart-phone.svg"><img alt="Chart: Silent step for new people" src="../assets/rooms/04-chart.svg" width="100%"></picture>

Only for the people it practised on, where it reached 99.7%. For the other new people it stayed at 37%. The practice was memorised, not carried over.

### How it was done

During sleep the model asks itself the two-step question about half of the new people, answers it aloud, and trains its silent answer on that. The other half is the test.

*A four-block transformer, three seeds.*

### Files

[Script](../code/04_uykuda_icsellestirme.py) · [Run log](../code/results/04_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 04](../code/results/04_uykuda_icsellestirme.png)

</details>

### Go on

<p><a href="03-new-facts-meet-old.md" title="Previous: Two hundred newcomers arrive tonight. Whose lights go out?"><img alt="Previous: The town at night" src="../assets/house/03.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="05-a-shared-memory.md" title="Next: The headline says it works. Look at it through the glass."><img alt="Next: The front page" src="../assets/house/05.svg" width="25%" align="top"></a></p>
