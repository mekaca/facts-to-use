<a href="https://mekaca.github.io/facts-to-use/21/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/21-still.webp"><img alt="A short film of the room “The theatre”. Click to play in it." src="../assets/rooms/21.webp" width="100%"></picture></a>

# 21 · Many facts

**Does the gate work with many facts?**

*The theatre* is the room for this experiment. Fifty people, one question. Swing the light. [Go in and play.](https://mekaca.github.io/facts-to-use/21/)

### Guess first

Fifty people sit in the audience, and the question is about one. With one person the model scored 47 points. And now?

<details>
<summary><picture><img alt="Nearly the same" src="../assets/rooms/21-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** 3 points are left. When it finds the right seat and reads again, 31.

</details>

<details>
<summary><picture><img alt="Nothing can be done" src="../assets/rooms/21-b.svg" width="336" align="middle"></picture></summary>
<br>

**It can.** 3 points are left. But when the model finds the right seat itself and reads again, it is back at 31.

</details>

<details>
<summary><picture><img alt="Lost, until it looks again" src="../assets/rooms/21-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 3 points at first sight, 31 on the second reading. It finds the right seat 94% of the time.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/21-chart-phone.svg"><img alt="Chart: Silent step, points above chance" src="../assets/rooms/21-chart.svg" width="100%"></picture>

Yes. Among 50 facts the silent step rises from 3 to 31 points above chance, and the model still picks the right fact 94% of the time.

### How it was done

The prompts of the last experiments are extended to 50 facts, with and without the gate.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/21_cok_olgu.py) · [Results](../code/results/21_sonuclar.json) · [Run log](../code/results/21_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 21](../code/results/21_cok_olgu.png)

</details>

### Go on

<p><a href="20-reading-again.md" title="Previous: Black out what you do not need. Then read again."><img alt="Previous: The black marker" src="../assets/house/20.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="22-a-larger-model.md" title="Next: Throw fifty facts to a small juggler and a big one."><img alt="Next: The jugglers" src="../assets/house/22.svg" width="25%" align="top"></a></p>
