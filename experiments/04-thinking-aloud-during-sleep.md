# 4. Can a network teach itself to skip the middle step?

**Only for the people it practised with.**

Naming the city first, the network always finds a new person’s country. So it taught itself: answer in two steps, then learn that answer in one. Does the skill carry over?

<a href="https://mekaca.github.io/facts-to-use/04/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/04-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/04-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/04-dark.webp"><img alt="Can a network teach itself to skip the middle step? Only for the people it practised with. Right about people it left out: 37%." src="../assets/04-light.webp" width="100%"></picture></a>

| The people it practised with | Right in one step |
|---|---|
| Before the practice | <img alt="" src="../assets/bars/40.svg" width="160" height="16"> **40%** |
| After the practice<br><sub>Its own two-step answers were good teachers.</sub> | <img alt="" src="../assets/bars/100.svg" width="160" height="16"> **100%** |
| **Other new people** |  |
| Before the practice | <img alt="" src="../assets/bars/42.svg" width="160" height="16"> **42%** |
| After the practice<br><sub>It learned the answers, not the skill.</sub> | <img alt="" src="../assets/bars/37.svg" width="160" height="16"> **37%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/04/)**

## What it means

The practice turned two-step answers into one-step answers, person by person. That is learning by heart. For the people left out nothing improved.

Nothing old was lost this time. The network replayed what it knew while it practised, and all of the old facts were still there afterwards.

## How we tested it

The small network of experiment 03, three runs with 200 new people each. The new facts were first written into the memory. Then came a sleep: the network asked itself about half of the new people in two steps and trained on its own answers in one. A sleep with replay but without this practice left both halves at 34 to 36%. Learning everything at once gives 50%.

[Script](../code/04_uykuda_icsellestirme.py) · [Run log](../code/results/04_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 4](../code/results/04_uykuda_icsellestirme.png)

</details>

## What we asked next

Perhaps the new fact is stored at the wrong depth of the network to be of use in the second step.

---

[All experiments](README.md)<br>
[← 3. Does a new fact combine with what is known?](03-new-facts-meet-old.md)<br>
[5. Does it help to read the same memory twice? →](05-a-shared-memory.md)
