<a href="https://mekaca.github.io/facts-to-use/18/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/rooms/18-still.webp"><img alt="A short film of the room “The glass”. Click to play in it." src="../assets/rooms/18.webp" width="100%"></picture></a>

# 18 · The blurred bridge

**Why does the silent step fade with a few similar facts?**

*The glass* is the room for this experiment. Drop other cities into the water and watch yours fade. [Go in and play.](https://mekaca.github.io/facts-to-use/18/)

### Guess first

One fact in the prompt, and the model finds the region silently. Now drop in four facts about other people from the same country. What happens to the city it has in mind?

<details>
<summary><picture><img alt="It stays clear" src="../assets/rooms/18-a.svg" width="336" align="middle"></picture></summary>
<br>

**No.** The silent step falls from 47 to 16 points.

</details>

<details>
<summary><picture><img alt="It is gone" src="../assets/rooms/18-b.svg" width="336" align="middle"></picture></summary>
<br>

**Not quite.** Three quarters of it are still there. The rest belongs to other people.

</details>

<details>
<summary><picture><img alt="It mixes with the others" src="../assets/rooms/18-c.svg" width="336" align="middle"></picture></summary>
<br>

**Right.** About a quarter now comes from the other cities, and the silent step falls from 47 to 16 points.

</details>

### What came out

<picture><source media="(max-width: 640px)" srcset="../assets/rooms/18-chart-phone.svg"><img alt="Chart: Silent step, points above chance" src="../assets/rooms/18-chart.svg" width="100%"></picture>

The city in the middle gets mixed with the cities of the other facts. With five facts, about a quarter of it comes from them. Hiding the others in the second half of the network brings the step back.

### How it was done

A fact is placed among facts about other people in the same country. The city the model is holding is read from its inner state, and the other facts are hidden from the question in chosen layers.

*Qwen2.5-0.5B, three seeds.*

### Files

[Script](../code/18_kopru_karisimi.py) · [Results](../code/results/18_sonuclar.json) · [Run log](../code/results/18_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![Original figure of experiment 18](../code/results/18_kopru_karisimi.png)

</details>

### Go on

<p><a href="17-the-binding-code.md" title="Previous: Let a few ghosts stand in line in front of you."><img alt="Previous: The waiting line" src="../assets/house/17.svg" width="25%" align="top"></a><a href="../README.md" title="Back to the house"><img alt="Back to the house" src="../assets/house/home.svg" width="25%" align="top"></a><a href="19-sharper-reading.md" title="Next: Focus as hard as you like. Then pick one person."><img alt="Next: The camera" src="../assets/house/19.svg" width="25%" align="top"></a></p>
