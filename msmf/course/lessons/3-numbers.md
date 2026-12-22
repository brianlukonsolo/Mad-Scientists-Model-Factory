@part numbers | Turning the world into numbers | prep | Text, categories and measurements, made readable for a model.

# tfidf | Counting words: TF-IDF | 11
The simplest way to turn text into numbers is to count words, and to count rare words for more.

Make a list of every word in the training data. That list is the **vocabulary**. Now describe each message by how often each vocabulary word appears in it. "Where is my parcel" becomes a long list, nearly all zeros, with a 1 at *where*, *is*, *my* and *parcel*. This is called a **bag of words**, because the order is thrown away.

Plain counts have a flaw. "The" appears everywhere and says nothing, while "refund" is rare and says a lot. **TF-IDF** fixes that by multiplying two numbers:

- **TF**, term frequency: how often the word appears in this message.
- **IDF**, inverse document frequency: how rare the word is across all messages.

:::eq
name: TF-IDF
math: \text{score} = (1 + \log c) \times (1 + \log \frac{1 + N}{1 + n})
plain: score = (1 + log(times in this message)) × (1 + log((1 + all messages) ÷ (1 + messages with the word)))
words: A word scores high when it appears in this message but in few others.
example: Take 1,200 messages. "Refund" is in 60 of them: 1 + log(1201 ÷ 61) = 1 + 2.98 = 3.98. "The" is in 1,000: 1 + log(1201 ÷ 1001) = 1 + 0.18 = 1.18. So "refund" counts more than three times as much.
symbols:
  \text{score} = the TF-IDF score | The number that describes this word in this message.
  c = c, the count | How many times the word appears in this message.
  N = N, all messages | How many training messages there are.
  n = n, messages with the word | How many training messages contain this word at least once.
:::

Afterwards, each message's list is scaled to the same length, so that long messages do not count more than short ones.

## Phrases and spelling

- **Word pairs.** "Not good" means something that "not" and "good" do not mean separately. Including pairs of neighbouring words brings back a little word order. A run of n words is called an **n-gram**.
- **Character pieces.** Cutting words into short runs of letters means that "refnd" still shares pieces with "refund". This helps with typos, slang and made-up names.

## What it cannot do

To TF-IDF, "parcel" and "package" have nothing in common. If a word never appeared in training, it is simply ignored. The next but one lesson fixes that.

:::try
- [go=node:features; at=Phrase length; check=node:features] Open the Features block. Phrases up to 2 words are included, and pieces found in fewer than 2 rows are dropped.
- [go=node:features; at=Look at; check=cfg:features.analyzer=both] Under Look at, choose Both, so that character pieces are used too. The practice messages contain typos, so this should help.
- [at=Run pipeline; check=run] Run the pipeline and compare the test accuracy with your first run. It is usually a point or two higher, at about 78%.
- [go=node:features; at=Look at; check=cfg:features.analyzer=word] Set Look at back to Words.
:::

:::quiz
Q: A word appears in every single message. What is its TF-IDF score like?
+ As low as it can be, because it does not tell messages apart
- Very high, because it is common
- Exactly zero, so it is deleted
A: The rarity part falls to its lowest value, 1. The word still counts a little, but every rarer word counts more.
:::

:::key
TF-IDF gives a word a high score when it is frequent here and rare elsewhere.
:::

# scaling-categories | Numbers and categories | 9
Even plain numbers need preparing. A model does not know that metres and millimetres differ.

## Put numbers on the same scale

Say you predict house prices from floor area (50 to 300) and number of bedrooms (1 to 6). The area values are far larger, so they dominate the weighted sum, and one learning rate cannot suit both. **Standardising** fixes it: shift each column so that its average is 0, and shrink or stretch it so that its typical spread is 1.

:::eq
name: Standardising a number
math: x' = \frac{x - \mu}{\sigma}
plain: new value = (value - average) ÷ typical spread
words: Say how far a value is from the average, measured in typical spreads.
example: Average area 120, spread 40. A house of 200 becomes (200 - 120) ÷ 40 = 2: two spreads above average.
symbols:
  x' = x prime, the new value | The same measurement on the new scale.
  x = x, the original value | For example a floor area.
  \mu = mu, the average | Add up all values in the training data and divide by how many there are.
  \sigma = sigma, the standard deviation | The typical distance from the average. In the previous part the same letter named the sigmoid: letters get reused in mathematics.
:::

:::eq
name: Standard deviation
math: \sigma = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2}
plain: spread = square root of the average of (value - average) × (value - average)
words: Measure how far each value is from the average, square those distances, average them, and take the square root.
example: Values 2, 4 and 6 have average 4. The squared distances are 4, 0 and 4, which average 2.67. The square root is 1.63.
symbols:
  \sigma = sigma, the standard deviation | The typical distance from the average.
  \mu = mu, the average | The middle of the values.
  x_i = x i, one value | One number from the column.
:::

Use the average and spread of the **training** data for everything, including the test set and future data. Working them out from the test set would be a small leak.

## Turn categories into switches

You cannot number the colours red 1, green 2, blue 3: the model would think that blue is three times red. Instead, give each category its own column that is 1 when it applies and 0 when it does not. This is **one-hot encoding**.

| colour | is_red | is_green | is_blue |
|---|---|---|---|
| green | 0 | 1 | 0 |
| blue | 0 | 0 | 1 |

MSMF does both for you. It scales number columns, turns category columns into switches, and gives rare categories one shared switch.

:::try
- [go=node:features; at=Categories per column; check=node:features] In the Features block, the table shows what each input column becomes. Categories per column limits how many switches one column may use.
:::

:::quiz
Q: The average delivery time is 30 minutes with a spread of 10. What does 15 minutes become after standardising?
- 0.5
- 1.5
+ -1.5
A: (15 - 30) ÷ 10 = -1.5. The minus sign says that it is below average.
:::

:::key
Put numbers on one scale, and give each category its own switch. Learn both from the training data only.
:::

# embeddings | Embeddings: meaning as a position | 11
An embedding places words or sentences on a map, where similar meanings sit close together.

TF-IDF sees "parcel" and "package" as unrelated. An **embedding** is a list of numbers that describes meaning, so those two get nearly the same list. You can picture it as a position on a map. A real map has two directions, while an embedding commonly has 384 or 768.

:::demo embedding | Pick two sentences. The closer their arrows point, the closer their meaning.

## Where do the numbers come from?

They are learned. A large model is trained on huge amounts of text, with tasks such as guessing hidden words. To do that well, it has to give similar words similar numbers. No one decides what each number means, and most of them mean nothing a person could name.

## Measuring similarity

Picture each embedding as an arrow from the centre of the map. Two arrows that point the same way have similar meaning. **Cosine similarity** measures that.

:::eq
name: Cosine similarity
math: \text{sim}(a, b) = \frac{a \cdot b}{\norm a \norm \norm b \norm}
plain: similarity = (a1 × b1 + a2 × b2 + ...) ÷ (length of a × length of b)
words: Multiply matching items and add them up, then divide by the lengths of both arrows, so that only the direction counts.
example: For a = (3, 4) and b = (4, 3): the dot product is 12 + 12 = 24, and both lengths are 5. So the similarity is 24 ÷ 25 = 0.96, nearly the same direction.
symbols:
  \text{sim} = similarity | 1 means the same direction, 0 means unrelated, -1 means opposite.
  a = a, the first embedding | A list of numbers for one text.
  b = b, the second embedding | A list of numbers for the other text.
:::

The length of an arrow comes from Pythagoras: $\norm a \norm = \sqrt{a_1^2 + a_2^2 + \dots}$. Square each number, add them, and take the square root.

## When to use which

- **TF-IDF** is quick, needs no download, and is strong when the same words keep coming back.
- **Sentence embeddings** handle paraphrases and words that never appeared in your training data. They need a one-time download of a pretrained encoder, and run more slowly.

Embeddings also power semantic search, recommendations, duplicate detection and the retrieval systems you will meet later.

:::try
- [go=node:features; at=Text features; check=node:features] In the Features block, Text becomes offers TF-IDF or Sentence embeddings. Switching downloads an encoder of about 90 MB on the first run. Try it if you like: choose Sentence embeddings, run, and compare. Set it back to TF-IDF afterwards.
:::

:::quiz
Q: Two sentences share no words, and their embeddings have a similarity of 0.92. What does that suggest?
- One of the embeddings is broken
+ They probably mean nearly the same thing
- They are unrelated, because they share no words
A: Embeddings compare meaning, not spelling. "The parcel never came" and "my package is missing" can score very high.
:::

:::key
An embedding is a position on a map of meaning. Close together means similar.
:::
