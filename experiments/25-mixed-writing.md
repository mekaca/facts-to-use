<a href="https://mekaca.github.io/facts-to-use/25/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/25-still.webp"><img alt="A short film of the room “The three shadows”. Click to play in it." src="../assets/rooms/25.webp" width="100%"></picture></a>

# 25 · Mixed writing

**Does writing a fact through two uses at once bring a third?**

*The three shadows* is the room for this experiment. Turn the block until two shadows read. Then look at the third. [Go in and play.](https://mekaca.github.io/facts-to-use/25/)

### Guess first

A fact is taught as a statement and as a game at the same time. Does a third use, which nobody taught, come for free?

<details>
<summary><picture><img alt="Yes" src="../assets/rooms/25-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** 30 points on the silent step. Comparing words, without any model, gives 29.

</details>

<details>
<summary><picture><img alt="It did in the trial" src="../assets/rooms/25-b.svg" width="336" align="middle"></picture></summary>
<br>

**True.** The trial run, with one seed and half as many people, showed 47 points. The full run gave 30, about what comparing words gives without any model.

</details>

<details>
<summary><picture><img alt="No" src="../assets/rooms/25-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** What was taught holds, at 97 and 99%. The silent step stays at 30 points, and comparing words alone gives 29.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/25-chart-phone.svg"><img alt="Chart: Silent step, points above chance" src="../assets/rooms/25-chart.svg" width="100%"></picture>

No. Both taught uses hold, at 97 and 99%. The untaught silent step stays where word similarity puts it without any model. A trial run had shown 47 points, and the full run did not repeat it.

### How it was done

Statements and the colour task are taught together. Regions never appear in training, so the silent step is a use the model was never shown.

*Qwen3-4B-Base, three seeds.*

### Files

[Script](../code/25_karma_yazim.py) · [Results](../code/results/25_sonuclar.json) · [Run log](../code/results/25_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 25](../code/results/25_karma_yazim.png)

</details>

### Go on

<p><a href="24-the-form-of-writing.md" title="Previous: A fact has a shape. Try it in the other hole."><img alt="Previous: The shape box" src="../assets/house/24.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="26-the-transfer-test.md" title="Next: Teach half of the room. Does it spread to the other half?"><img alt="Next: The yawn" src="../assets/house/26.svg" width="25%" align="top"></a></p>
