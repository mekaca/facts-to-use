<a href="https://mekaca.github.io/facts-to-use/19/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/19-still.webp"><img alt="A short film of the room “The camera”. Click to play in it." src="../assets/rooms/19.webp" width="100%"></picture></a>

# 19 · Sharper reading

**Does sharpening attention fix it?**

*The camera* is the room for this experiment. Focus as hard as you like. Then pick one person. [Go in and play.](https://mekaca.github.io/facts-to-use/19/)

### Guess first

Five people are in the picture, and the question is about one. The picture is blurred. What brings it back?

<details>
<summary><picture><img alt="Turning the ring harder" src="../assets/rooms/19-a.svg" width="336" align="middle"></picture></summary>
<br>

**Only a little.** 16 points become 23.

</details>

<details>
<summary><picture><img alt="Picking one person first" src="../assets/rooms/19-b.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 16 points become 40. The model could do it alone: one of its layers points to the right person 98 to 99% of the time.

</details>

<details>
<summary><picture><img alt="Nothing" src="../assets/rooms/19-c.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Pick the right person first, and 16 points become 40.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/19-chart-phone.svg"><img alt="Chart: Silent step among five facts, points above chance" src="../assets/rooms/19-chart.svg" width="100%"></picture>

Only a little. Choosing the right fact first and reading that one alone fixes it fully. The model could make this choice itself: layer 16 points to the right fact 98 to 99% of the time.

### How it was done

Attention to the facts is sharpened in the second half of the network. In other runs one fact is chosen first, and the rest are hidden.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/19_keskin_okuma.py) · [Results](../code/results/19_sonuclar.json) · [Run log](../code/results/19_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 19](../code/results/19_keskin_okuma.png)

</details>

### Go on

<p><a href="18-the-blurred-bridge.md" title="Previous: Drop other cities into the water and watch yours fade."><img alt="Previous: The glass" src="../assets/house/18.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="20-reading-again.md" title="Next: Black out what you do not need. Then read again."><img alt="Next: The black marker" src="../assets/house/20.svg" width="25%" align="top"></a></p>
