<a href="https://mekaca.github.io/facts-to-use/08/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/08-still.webp"><img alt="A short film of the room “The safe”. Click to play in it." src="../assets/rooms/08.webp" width="100%"></picture></a>

# 8 · A sparse memory in a real model

**Do these results carry over to a real language model?**

*The safe* is the room for this experiment. The fact is in there. Find the words that open it. [Go in and play.](https://mekaca.github.io/facts-to-use/08/)

### Guess first

The new fact went into a small memory beside a real language model. The model finishes the sentence it was taught with. Now ask for the same fact in other words.

<details>
<summary><picture><img alt="It answers" src="../assets/rooms/08-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** 1% of the time. The fact is locked inside its own sentence.

</details>

<details>
<summary><picture><img alt="It answers half the time" src="../assets/rooms/08-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Far from it: 1%. The fact is locked inside its own sentence.

</details>

<details>
<summary><picture><img alt="The safe stays shut" src="../assets/rooms/08-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** 1%. Training all weights instead is dynamite: 55% of the new facts come out, and only 33% of the capitals the model knew survive.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/08-chart-phone.svg"><img alt="Chart: After writing 150 facts" src="../assets/rooms/08-chart.svg" width="100%"></picture>

Only the protection does. Training all weights made the model answer with taught cities almost everywhere, and the capitals it knew fell to 33%. A sparse memory damaged nothing, but the new fact stayed locked inside the sentence it was taught in.

### How it was done

150 invented people each get a real city. The facts are written into Qwen2.5-0.5B by training all weights, or into a sparse memory beside one of its layers.

*Qwen2.5-0.5B, one seed.*

### Files

[Script](../code/08_gercek_model.py) · [Diagnosis script](../code/08_teshis.py) · [Results](../code/results/08_sonuclar.json) · [Run log](../code/results/08_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 08](../code/results/08_gercek_model.png)

</details>

### Go on

<p><a href="07-when-memorising-is-expensive.md" title="Previous: When is it cheaper to think than to memorise?"><img alt="Previous: The notebook" src="../assets/house/07.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="09-write-at-the-name.md" title="Next: Ink one word or all of them. Which print comes out sharp?"><img alt="Next: The print shop" src="../assets/house/09.svg" width="25%" align="top"></a></p>
