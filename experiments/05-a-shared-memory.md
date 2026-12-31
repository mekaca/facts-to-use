<a href="https://mekaca.github.io/facts-to-use/05/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/05-still.webp"><img alt="A short film of the room “The front page”. Click to play in it." src="../assets/rooms/05.webp" width="100%"></picture></a>

# 5 · A shared memory

**Does reading the same memory at two depths make facts combine?**

*The front page* is the room for this experiment. The headline says it works. Look at it through the glass. [Go in and play.](https://mekaca.github.io/facts-to-use/05/)

### Guess first

Three runs of the same experiment. On average the new idea lifts the result from 41 to 47%. What do you print on the front page?

<details>
<summary><picture><img alt="It works" src="../assets/rooms/05-a.svg" width="336" align="middle"></picture></summary>
<br>

**Too early.** The whole gain comes from one of the three runs. The other two stand still.

</details>

<details>
<summary><picture><img alt="It works a little" src="../assets/rooms/05-b.svg" width="336" align="middle"></picture></summary>
<br>

**An average can mislead.** Not one run rose a little. One took off, and two stood still.

</details>

<details>
<summary><picture><img alt="Show me the three runs" src="../assets/rooms/05-c.svg" width="336" align="middle"></picture></summary>
<br>

**Good instinct.** One took off, and two stood still. The average hides that.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/05-chart-phone.svg"><img alt="Chart: Silent step for new people" src="../assets/rooms/05-chart.svg" width="100%"></picture>

Not reliably. New people rise from 41 to 47%, and the whole gain comes from one of the three seeds. Where a fact is stored is not the bottleneck on its own.

### How it was done

The sparse memory is read in two blocks of the network instead of one, so that a new fact is available both early and late.

*A four-block transformer, three seeds.*

### Files

[Script](../code/05_paylasilan_bellek.py) · [Run log](../code/results/05_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 05](../code/results/05_paylasilan_bellek.png)

</details>

### Go on

<p><a href="04-thinking-aloud-during-sleep.md" title="Previous: Choose who practises in their sleep. Then wake everyone."><img alt="Previous: The dormitory" src="../assets/house/04.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="06-inner-speech.md" title="Next: Hold the door open. Training wants it shut."><img alt="Next: The closing door" src="../assets/house/06.svg" width="25%" align="top"></a></p>
