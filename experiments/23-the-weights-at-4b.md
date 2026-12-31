<a href="https://mekaca.github.io/facts-to-use/23/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/23-still.webp"><img alt="A short film of the room “The reflex”. Click to play in it." src="../assets/rooms/23.webp" width="100%"></picture></a>

# 23 · The weights at 4B

**Does a fact written into the weights combine in the larger model?**

*The reflex* is the room for this experiment. Tap the knee. It always says the same thing. [Go in and play.](https://mekaca.github.io/facts-to-use/23/)

### Guess first

Now the facts go into the weights of that larger model. It says the right city 99% of the time. And the region, silently?

<details>
<summary><picture><img alt="As good as with a note" src="../assets/rooms/23-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** 18 points. With the fact on a note in front of it, 70.

</details>

<details>
<summary><picture><img alt="About half as good" src="../assets/rooms/23-b.svg" width="336" align="middle"></picture></summary>
<br>

**Less than that.** 18 points against 70. Even comparing words, without any model, gives 28.

</details>

<details>
<summary><picture><img alt="Worse than comparing words" src="../assets/rooms/23-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 18 points. Comparing the words alone, without any model, gives 28. With the fact on a note in front of it, 70.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/23-chart-phone.svg"><img alt="Chart: Silent step, points above chance" src="../assets/rooms/23-chart.svg" width="100%"></picture>

No. It is recalled 99% of the time, yet the silent step is only 18 points above chance, against 70 with the fact in the prompt. Word similarity alone gives 28. Scale does not repair this side.

### How it was done

Facts about 150 people are written with LoRA, while a guard term keeps the model's answers about everyone else unchanged.

*Qwen3-4B-Base, three seeds.*

### Files

[Script](../code/23_agirlik_4b.py) · [Results](../code/results/23_sonuclar.json) · [Run log](../code/results/23_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 23](../code/results/23_agirlik_4b.png)

</details>

### Go on

<p><a href="22-a-larger-model.md" title="Previous: Throw fifty facts to a small juggler and a big one."><img alt="Previous: The jugglers" src="../assets/house/22.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="24-the-form-of-writing.md" title="Next: A fact has a shape. Try it in the other hole."><img alt="Next: The shape box" src="../assets/house/24.svg" width="25%" align="top"></a></p>
