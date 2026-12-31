<a href="https://mekaca.github.io/facts-to-use/15/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/15-still.webp"><img alt="A short film of the room “The luggage scanner”. Click to play in it." src="../assets/rooms/15.webp" width="100%"></picture></a>

# 15 · Patching from context

**When the fact is in the prompt, does the name carry the relation?**

*The luggage scanner* is the room for this experiment. Send a word through and see which suitcase is empty. [Go in and play.](https://mekaca.github.io/facts-to-use/15/)

### Guess first

The prompt says where Xiomara lives, and the model has read it. Has the city been packed into the name?

<details>
<summary><picture><img alt="Yes, right away" src="../assets/rooms/15-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Copied out of that prompt, the name carries nothing: 0% right answers, at every layer.

</details>

<details>
<summary><picture><img alt="Yes, deep inside" src="../assets/rooms/15-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** All layers were searched, and the city was in none of them.

</details>

<details>
<summary><picture><img alt="No, it looks back later" src="../assets/rooms/15-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** The model finds the answer when it is asked, by looking back at the city. Copy the city instead of the name, and 27% of the answers are right.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/15-chart-phone.svg"><img alt="Chart: Where does the person live? Right answers" src="../assets/rooms/15-chart.svg" width="100%"></picture>

No. Copying the name's inner state out of such a prompt did nothing at any layer. The model finds the answer at the moment it is asked, by looking back at the city.

### How it was done

Nothing is trained. The inner state at the name is copied from a prompt that says where the person lives into one that does not, layer by layer.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/15_baglam_yamasi.py) · [Results](../code/results/15_sonuclar.json) · [Run log](../code/results/15_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 15](../code/results/15_baglam_yamasi.png)

</details>

### Go on

<p><a href="14-writing-in-two-places.md" title="Previous: Look up Xiomara Varga. The entry is under places."><img alt="Previous: The encyclopaedia" src="../assets/house/14.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="16-an-attention-memory.md" title="Next: Everybody gets the same ticket. Guess whose coat you get."><img alt="Next: The cloakroom" src="../assets/house/16.svg" width="25%" align="top"></a></p>
