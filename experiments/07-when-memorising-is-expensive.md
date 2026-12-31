<a href="https://mekaca.github.io/facts-to-use/07/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/07-still.webp"><img alt="A short film of the room “The notebook”. Click to play in it." src="../assets/rooms/07.webp" width="100%"></picture></a>

# 7 · When memorising is expensive

**Does a model learn to combine when memorising is expensive?**

*The notebook* is the room for this experiment. When is it cheaper to think than to memorise? [Go in and play.](https://mekaca.github.io/facts-to-use/07/)

### Guess first

Six rooms, and still the network learns every answer by heart instead of thinking through the city. What finally changes that?

<details>
<summary><picture><img alt="A better memory" src="../assets/rooms/07-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** Rooms 3 to 5 tried several memories. Where a fact is kept was not the problem.

</details>

<details>
<summary><picture><img alt="An inner voice" src="../assets/rooms/07-b.svg" width="336" align="middle"></picture></summary>
<br>

**No.** That was room 6. Training closed the door on it.

</details>

<details>
<summary><picture><img alt="Too much to learn by heart" src="../assets/rooms/07-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** With one question per city the silent step reaches 38%, with eight questions 71%. Thinking had become cheaper.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/07-chart-phone.svg"><img alt="Chart: Silent step" src="../assets/rooms/07-chart.svg" width="100%"></picture>

Yes. With eight attributes per city the silent step reaches 71%, against 38% with one. After a long sleep all old facts are kept and new people reach 58%. So the first stage ends with this answer: what was missing is not a part of the network but a pressure to combine.

### How it was done

Every city gets one attribute or eight. With eight, memorising each answer on its own costs eight times as much as going through the city.

*A four-block transformer, three seeds.*

### Files

[Script](../code/07_pahali_ezber.py) · [Sleep script](../code/07b_pahali_ezber_uyku.py) · [Results](../code/results/07b_ozet.txt) · [Run log](../code/results/07_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 07](../code/results/07_pahali_ezber.png)

</details>

### Go on

<p><a href="06-inner-speech.md" title="Previous: Hold the door open. Training wants it shut."><img alt="Previous: The closing door" src="../assets/house/06.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="08-a-sparse-memory-in-a-real-model.md" title="Next: The fact is in there. Find the words that open it."><img alt="Next: The safe" src="../assets/house/08.svg" width="25%" align="top"></a></p>
