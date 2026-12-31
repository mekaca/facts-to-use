<a href="https://mekaca.github.io/facts-to-use/06/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/06-still.webp"><img alt="A short film of the room “The closing door”. Click to play in it." src="../assets/rooms/06.webp" width="100%"></picture></a>

# 6 · Inner speech

**Does an inner-speech channel that turns the middle result into words help?**

*The closing door* is the room for this experiment. Hold the door open. Training wants it shut. [Go in and play.](https://mekaca.github.io/facts-to-use/06/)

### Guess first

Between two steps of a thought, the network may whisper a word to itself. The door for it starts half open. What does training do with the door?

<details>
<summary><picture><img alt="It opens it" src="../assets/rooms/06-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Of the 50% at the start, 2.8% are left at the end.

</details>

<details>
<summary><picture><img alt="It leaves it alone" src="../assets/rooms/06-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** It pushes the door nearly shut, from 50% down to 2.8%.

</details>

<details>
<summary><picture><img alt="It closes it" src="../assets/rooms/06-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 2.8% is left. The reason came out later: in this small world the network had learned all answers by heart. It had nothing to tell itself.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/06-chart-phone.svg"><img alt="Chart: How open the channel is" src="../assets/rooms/06-chart.svg" width="100%"></picture>

No. Training closed the channel, and it never said the city. A closer look explained why: in this world the model had never combined facts at all. It had memorised the answers.

### How it was done

Between the two steps, the network's inner state is turned into its most likely word and fed back in, through a gate that starts half open.

*A four-block transformer, one seed.*

### Files

[Script](../code/06_ic_konusma.py) · [Diagnosis script](../code/06_teshis.py) · [Run log](../code/results/06_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 06](../code/results/06_ic_konusma.png)

</details>

### Go on

<p><a href="05-a-shared-memory.md" title="Previous: The headline says it works. Look at it through the glass."><img alt="Previous: The front page" src="../assets/house/05.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="07-when-memorising-is-expensive.md" title="Next: When is it cheaper to think than to memorise?"><img alt="Next: The notebook" src="../assets/house/07.svg" width="25%" align="top"></a></p>
