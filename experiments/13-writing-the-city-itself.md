# 13. Should a memory store the sentence or the city itself?

**The sentence is said, the city is used.**

Stored as a sentence, <em>Xiomara Varga lives in Calgary</em> gets repeated but not used. Now we train the memory toward something else: at the name, the model should compute the same as it does for the word <em>Calgary</em>.

<a href="https://mekaca.github.io/facts-to-use/13/"><picture><source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="../assets/13-dark-phone.webp"><source media="(max-width: 640px)" srcset="../assets/13-light-phone.webp"><source media="(prefers-color-scheme: dark)" srcset="../assets/13-dark.webp"><img alt="Should a memory store the sentence or the city itself? The sentence is said, the city is used. Right region, the city stored: 38%." src="../assets/13-light.webp" width="100%"></picture></a>

| Stored as a sentence | Right answers |
|---|---|
| Where does the person live? | <img alt="" src="../assets/bars/82.svg" width="160" height="16"> **82%** |
| Which region does the person live in? | <img alt="" src="../assets/bars/2.svg" width="160" height="16"> **2%** |
| **Stored as the city itself** |  |
| Where does the person live?<br><sub>Mostly it names a country or another city.</sub> | <img alt="" src="../assets/bars/19.svg" width="160" height="16"> **19%** |
| Which region does the person live in?<br><sub>Guessing within the country would give 14%.</sub> | <img alt="" src="../assets/bars/38.svg" width="160" height="16"> **38%** |

**[Guess the numbers yourself](https://mekaca.github.io/facts-to-use/13/)**

## What it means

The two ways of storing teach two different things. The sentence teaches the model to say <em>Calgary</em> after the name. The city itself lets it go on to the region, but it no longer says the city.

We also trained the memory on both at once. That gave a bit of each: 51% for the city, 10% for the region.

## How we tested it

Qwen2.5-0.5B, 450 invented people in three runs. The memory sits beside layer 4 and writes only at the name. <em>The city itself</em> means the state the model has at layer 8 after reading <em>Note: Calgary</em>. The region was asked in two wordings, so there are 900 answers.

[Script](../code/13_cift_yazim.py) · [Results](../code/results/13_sonuclar.json) · [Run log](../code/results/13_kayit.txt)

<details>
<summary>The original figure, with labels in Turkish</summary>
<br>

![The original figure of experiment 13](../code/results/13_cift_yazim.png)

</details>

## What we asked next

If the name now works like a city, does the model still know it belongs to a person?

---

[All experiments](README.md)<br>
[← 12. With the city put inside, can it find the region?](12-the-patching-test.md)<br>
[14. Does the model still see a person, or a city? →](14-writing-in-two-places.md)
