<a href="https://mekaca.github.io/facts-to-use/17/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/17-still.webp"><img alt="A short film of the room “The waiting line”. Click to play in it." src="../assets/rooms/17.webp" width="100%"></picture></a>

# 17 · The binding code

**Can the code that keeps facts apart be supplied when they are written?**

*The waiting line* is the room for this experiment. Let a few ghosts stand in line in front of you. [Go in and play.](https://mekaca.github.io/facts-to-use/17/)

### Guess first

Every fact was stored alone, and every one believes it is first in line. Ten of them are waiting. What helps?

<details>
<summary><picture><img alt="Tell them their place" src="../assets/rooms/17-a.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** A few made-up facts stand in front while a fact is stored, and are thrown away afterwards. Recall rises from 40 to 88%.

</details>

<details>
<summary><picture><img alt="Read them all together" src="../assets/rooms/17-b.svg" width="336" align="middle"></picture></summary>
<br>

**That works, too.** It gives 84%. But then the memory has to read everything at once. Telling each fact its place gives 88% without that.

</details>

<details>
<summary><picture><img alt="Nothing" src="../assets/rooms/17-c.svg" width="336" align="middle"></picture></summary>
<br>

**No.** A place in line is enough. Recall rises from 40 to 88%.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/17-chart-phone.svg"><img alt="Chart: Recall, %" src="../assets/rooms/17-chart.svg" width="100%"></picture>

Yes. The code is a place in line: first fact, second fact. A stored fact that is given its place works about as well as text read together. The silent step still fades after two to five facts.

### How it was done

Each fact is encoded behind a number of placeholder facts, which are then thrown away. That gives it a place in line without its ever seeing the others.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/17_baglama_kodu.py) · [Results](../code/results/17_sonuclar.json) · [Run log](../code/results/17_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 17](../code/results/17_baglama_kodu.png)

</details>

### Go on

<p><a href="16-an-attention-memory.md" title="Previous: Everybody gets the same ticket. Guess whose coat you get."><img alt="Previous: The cloakroom" src="../assets/house/16.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="18-the-blurred-bridge.md" title="Next: Drop other cities into the water and watch yours fade."><img alt="Next: The glass" src="../assets/house/18.svg" width="25%" align="top"></a></p>
