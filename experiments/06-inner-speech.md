# 6. Does an inner voice help a network combine facts?

**No. It never says the city, and training shuts it out.**

We gave the network an inner voice: halfway through it picks one word and hears it. Will it pick the city?

<a href="https://mekaca.github.io/facts-to-use/06/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/06-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/06-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/06-dark.webp"><img alt="Does an inner voice help a network combine facts? No. It never says the city, and training shuts it out. The voice says the right city: 0%." src="../assets/06-light.webp" width="100%"></picture></a>

| What does the voice say? | Share of 1,200 people |
|---|---|
| The city where the person lives<br><sub>For most people it just says “lives”.</sub> | <img alt="" src="../assets/bars/0.svg" width="160" height="16"> **0%** |
| **How much of it does the network hear?** |  |
| Before training | <img alt="" src="../assets/bars/50.svg" width="160" height="16"> **50%** |
| After training<br><sub>Training closed the channel almost completely.</sub> | <img alt="" src="../assets/bars/3.svg" width="160" height="16"> **3%** |
| **New people: which country?** | **Right in one step** |
| Without the voice | <img alt="" src="../assets/bars/37.svg" width="160" height="16"> **37%** |
| With the voice | <img alt="" src="../assets/bars/36.svg" width="160" height="16"> **36%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/06/)**

## What it means

The network had no use for the city. We looked into every layer: even for people it always got right, the city could not be read anywhere, and the country appeared only in the last layer. It had learned each person’s country by heart.

So the results of experiments 03 to 05 were not combining. The 35 to 50% for new people were at best a weak side effect.

## How we tested it

When the network says the city aloud, two steps always work. So we built the network of experiment 05 with a channel after layer 2. It reads the most likely word out of its state and feeds it back in, through a gate that starts half open. Only the final answers are trained, never the word. One run: as the mechanism was never learned, we did not repeat it.

[Script](../code/06_ic_konusma.py) · [Diagnosis script](../code/06_teshis.py) · [Run log](../code/results/06_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 6](../code/results/06_ic_konusma.png)

</details>

## What we asked next

In this world nothing rewarded combining. Learning by heart was just as cheap. What if it is not?

---

[All experiments](README.md)<br>
[← 5. Does it help to read the same memory twice?](05-a-shared-memory.md)<br>
[7. What if learning by heart costs too much? →](07-when-memorising-is-expensive.md)
