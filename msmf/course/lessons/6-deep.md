@part deep | Deep networks for text and images | layer | Convolutions, attention, transformers and borrowing what others have learned.

# text-cnn | Seeing word order: the Text CNN | 10
"Good, not bad" and "bad, not good" contain the same words. To tell them apart, a model has to see order.

A **convolution** is a small detector that slides along its input. In text, a filter of width 3 looks at words 1 to 3, then 2 to 4, then 3 to 5. At each stop it gives a score: how well does this window match the phrase I look for?

:::demo convolution | Press the arrow to slide the filter along the sentence.

The stages of a **Text CNN** are:

1. **Embedding.** Each word becomes a list of numbers, learned during training.
2. **Convolution.** Hundreds of filters slide along, some 3 words wide, some 4, some 5. Each learns to spot a different pattern.
3. **Max pooling.** For each filter, keep only its highest score. That answers "did this phrase appear anywhere?", wherever it was.
4. **Output.** An ordinary layer turns those answers into label scores.

:::eq
name: One filter at one position
math: c_i = f(w \cdot x_{i:i+2} + b)
plain: match at position i = bend(weights × the three words starting at i, added up, + bias)
words: Take a dot product between the filter and a window of three words. Slide along by one and repeat.
example: A filter that learned "not turn on" scores high when those words are in the window, and low elsewhere.
symbols:
  c_i = c i, the match at position i | High when the window looks like the filter's phrase.
  f = f, the activation | The bending function.
  w = w, the filter's weights | The phrase it looks for, as numbers. The same weights are used at every position.
  x_{i:i+2} = the window | The embeddings of the words at positions i, i + 1 and i + 2.
  b = b, the bias | The starting value.
:::

Using the same filter everywhere is called **weight sharing**. A phrase learned at the start of a message is recognised at the end too, and the model needs far fewer weights.

:::try
- [go=node:layers; at=Text CNN; do=set:model.template=textcnn] Switch to a model that sees word order.
- [go=node:layers; at=Filter widths] It looks at 3, 4 and 5 words at a time.
- [at=Run pipeline; do=run] Train it. It takes a little longer.
- [go=tab:evaluation; at=Accuracy] Test accuracy should be about 81%, better than the linear model's 77%. Some practice messages say one thing and then "but" another. Only a model that sees word order can tell which part counts.
:::

:::quiz
Q: Why does max pooling keep only the highest score of each filter?
- To save disk space
+ Because it matters that the phrase appears, not where
- Because the other scores are wrong
A: "Refund" at the start or at the end of a message means the same for its label.
:::

:::key
A convolution slides one small detector over the whole input. It sees local order cheaply.
:::

# attention | Attention: words looking at words | 13
In "the lamp fell on the table and it broke", what does "it" mean? You look back at the other words. Attention does the same.

A Text CNN only sees a few neighbouring words at a time. **Attention** lets every word look at every other word, however far apart, and decide which ones matter.

## Query, key, value

Think of a library. You arrive with a question (the **query**). Every book has a label on its spine (the **key**) and its contents (the **value**). You compare your question with every label, and take most from the books that match best.

Each word makes all three, by multiplying its embedding by three learned tables of weights:

- **Query:** what am I looking for?
- **Key:** what do I offer?
- **Value:** what do I pass on if I am chosen?

:::eq
name: Attention
math: \text{Attention}(Q, K, V) = \softmax(\frac{Q K^T}{\sqrt{d}}) V
plain: result = softmax(every query compared with every key ÷ square root of their length) × values
words: Compare each query with all keys using dot products. Turn the scores into percentages. Then mix the values in those proportions.
example: For "it", the percentages might be lamp 70%, table 20%, broke 10%. Its new meaning is 70% lamp's value, 20% table's and 10% broke's.
symbols:
  \text{Attention} = the result | A new, context-aware list of numbers for every word.
  Q = Q, the queries | A table with one row for each word: what it is looking for.
  K = K, the keys | A table with one row for each word: what it offers.
  V = V, the values | A table with one row for each word: what it passes on.
  K^T = K transposed | The key table flipped on its side, so that every query meets every key.
  d = d, the length of a key | Dividing by its square root keeps the scores from growing with size, which would make softmax too extreme.
:::

:::demo attention | Pick a word to see where it looks.

## Several heads

One set of queries, keys and values can follow only one kind of relationship. **Multi-head attention** runs several side by side. One head may link pronouns to nouns, another adjectives to what they describe. Their results are joined together.

## The cost

Every word is compared with every other. A text twice as long needs four times as many comparisons. That is why long inputs are expensive, and why so much research tries to make attention cheaper.

:::quiz
Q: You double the length of the input. How much more work is the attention step?
- Twice as much
+ Four times as much
- The same
A: Comparisons are length times length. Doubling both sides gives 2 × 2 = 4.
:::

:::key
Attention scores every pair of words, turns the scores into percentages, and mixes the words' information accordingly.
:::

# transformers | Transformers | 11
Stack attention and ordinary layers, repeat a few dozen times, and you have the design behind modern language models.

## From text to tokens

A transformer does not read whole words. It reads **tokens**: common words stay whole, and rare ones are cut into pieces, for example "refundable" into "refund" and "##able". A vocabulary of a few tens of thousands of pieces can spell anything, so no word is unknown.

## Telling it the order

Attention by itself has no idea which word came first. So **position information** is added to every token: it amounts to saying "I am the fifth token". Newer models rotate the queries and keys by an angle that depends on the position, a method called RoPE.

## One block

Each block has two parts, both with a skip connection and layer normalisation:

1. **Attention:** the tokens exchange information.
2. **Feed-forward:** a small two-layer network processes each token on its own.

:::eq
name: A transformer block
math: h = x + A(x) , y = h + M(h)
plain: h = input + attention(input), then output = h + feed-forward(h)
words: First let the tokens talk to each other, then let each one think. Both parts add to what was already there.
example: MiniLM, the default encoder in MSMF, stacks 6 of these blocks. Large language models stack 80 or more.
symbols:
  x = x, the input | One list of numbers for every token.
  A = A, attention | With its normalisation included.
  h = h, the halfway result | After attention, before the feed-forward part.
  M = M, the feed-forward network | Usually four times wider inside than outside.
  y = y, the output | Goes into the next block.
:::

## Readers and writers

- **Encoders**, such as BERT, see the whole text at once. They are best for understanding: classifying, searching, comparing.
- **Decoders**, such as GPT and Claude-style models, see only what came before and predict the next token. They are best for writing.

The Transformer family in MSMF uses encoders.

:::try
- [go=node:layers; at=Transformer fine-tune; do=set:model.template=transformer] Switch to the Transformer family.
- [go=node:layers; at=Layers of this model] These are its layers, from the word table at the top to your labels at the bottom. The next lesson explains what running it would do.
:::

:::quiz
Q: You want to sort support messages into groups. Which kind of transformer suits this best?
+ An encoder
- A decoder
- Neither, transformers only write text
A: You need to understand the whole message, not write a new one. A small encoder is accurate, fast and cheap for this.
:::

:::key
A transformer block is attention, then a small network, each added to its input. Repeat it many times.
:::

# transfer-learning | Fine-tuning: standing on shoulders | 11
Training a language model from nothing takes huge amounts of text. Adapting one to your task can take a few hundred examples.

Someone who reads English does not need to learn the alphabet to sort your messages. They need a few examples of your four trays. **Transfer learning** uses the same idea: start from a model that already understands language, and teach it only your task.

1. **Pretraining.** Someone trains a large model on general text, once, at great cost.
2. **A new head.** You replace its last layer with one that has your labels.
3. **Fine-tuning.** You train it on your data for a few epochs, with a **small** learning rate.

The learning rate matters most here. The pretrained weights hold valuable knowledge, and large steps would wipe it out. That is called **catastrophic forgetting**. Typical values are 0.00002 to 0.00005 (2e-5 to 5e-5), about a hundred times smaller than for a linear model.

## Freezing

You can **freeze** the lower layers so that they do not change. Lower layers hold general knowledge about language, while upper ones are more specific to a task. Freezing uses less memory, runs faster, and prevents overfitting when you have very few examples.

At the extreme, you freeze everything and train only the new head. That is what the Sentence embeddings option does.

## A sensible order to try things

1. **Linear on TF-IDF.** It takes seconds, and gives you a baseline.
2. **Sentence embeddings** with a small network. This handles paraphrases.
3. **Fine-tuned transformer.** Usually the most accurate, but slower and larger.

Stop at the first one that is good enough. The smaller model is cheaper to run every single day.

:::try
- [go=node:layers; at=Transformer fine-tune; do=set:model.template=transformer] Choose the Transformer family.
- [go=node:trainer; at=Learning rate] MSMF set this to 0.00003. A pretrained model needs only gentle changes.
- [at=Run pipeline; do=run] If you have a graphics card and an internet connection, run it. The first run downloads about 90 MB. Otherwise, press Skip this step.
- [go=tab:runs] Compare it with your earlier runs: accuracy, time and size.
:::

:::quiz
Q: You fine-tune a pretrained model with a learning rate of 0.01, and it performs worse than guessing. Why?
- It needs more epochs
+ The steps were so large that they destroyed what it knew
- Pretrained models do not work for classification
A: Use around 0.00003. Fine-tuning should nudge the weights, not replace them.
:::

:::key
Start from a model that already knows the language, and adapt it gently with a small learning rate.
:::

# images | Teaching a model to see | 10
An image is a grid of numbers. Convolutions turn it into edges, then shapes, then things.

A colour photo of 224 by 224 pixels has three numbers for each pixel: red, green and blue. That is 224 × 224 × 3 = 150,528 inputs. An ordinary layer of 1,000 units would need 150 million weights, and would have to learn separately what a cat looks like in every corner.

A **convolutional neural network** slides small square filters, often 3 by 3, across the picture:

- **Early layers** find edges and spots of colour.
- **Middle layers** combine those into textures and corners.
- **Late layers** combine those into eyes, wheels and letters.

In between, the picture is shrunk, so that later filters cover more of the scene.

:::eq
name: Size after a convolution
math: o = \frac{s - k + 2 p}{t} + 1
plain: output size = (input size - filter size + 2 × border) ÷ stride + 1, rounded down
words: How many positions the filter fits in, along one side.
example: Input 224, filter 3, border 1, stride 2: (224 - 3 + 2) ÷ 2 + 1 = 112.5, rounded down to 112. The picture is half as wide.
symbols:
  o = o, the output size | Pixels along one side after the layer.
  s = s, the input size | Pixels along one side before the layer.
  k = k, the filter size | Often 3.
  p = p, the padding | Empty pixels added around the border.
  t = t, the stride | How far the filter jumps each time. 2 halves the size.
:::

## Borrow the eyes too

Edges and textures are the same in any photo, so transfer learning works very well here. MSMF starts from networks trained on ImageNet, over a million labelled photos. With fewer than about 1,000 images, freeze the backbone and train only the last layer.

## More pictures for free

Flip a photo of a dog and it is still a dog. Showing the model flipped and cropped versions is **augmentation**. Only use changes that keep the label true: a mirrored "b" becomes a "d".

:::try
- [go=node:data] To train on images, you need a folder with one sub-folder for each label. In a pipeline of your own, you link that folder here, and choose Image CNN as the model family.
:::

:::quiz
Q: You have 300 photos in 3 groups. What is the best start?
- Train a large network from random weights
+ Use a pretrained backbone, frozen, and train the last layer
- Machine learning cannot work with 300 photos
A: The backbone already sees well. The 300 photos only have to teach it your three groups.
:::

:::key
Convolutions build from edges to objects. Start from pretrained weights unless you have a very large collection.
:::

# custom-networks | Writing your own network | 10
When the built-in families are not enough, you can write the network yourself in a few lines of PyTorch.

**PyTorch** is a Python library that most researchers use. You describe the layers, and it handles the gradients and the graphics card.

```
from torch import nn

model = nn.Sequential(
    nn.Linear(684, 256),   # 684 inputs, 256 units
    nn.GELU(),             # the bend
    nn.Dropout(0.1),       # switch off 10% while training
    nn.Linear(256, 4),     # one score for each label
)
```

You now know every line of that. The training loop that MSMF runs for you is short as well:

```
for inputs, labels in batches:
    scores = model(inputs)          # forward pass
    loss = loss_fn(scores, labels)  # how wrong?
    optimizer.zero_grad()           # forget the old gradients
    loss.backward()                 # backpropagation
    optimizer.step()                # one step downhill
```

## A network in MSMF

A custom network is a Python file with a name, some options, and a `build` function that returns the model. MSMF gives it the number of inputs and outputs, and does the rest: splits, training, scores and export.

:::try
- [go=node:layers; at=Custom plugin; do=set:model.template=plugin] Switch to a network that you write yourself.
- [go=node:layers; at=Write a new one; do=press; wait=Python code] Open the editor.
- [go=node:layers; at=Python code] A small working example is filled in. It has one hidden layer.
- [go=node:layers; at=File name; do=fill:my_network] Give your network a file name, or keep this one.
- [go=node:layers; at=Save network; do=press; wait=!Save network] Save it.
- [at=Check shapes; do=press; wait=Measured, per batch] Run your network once on one batch. If two layers do not fit together, you see an error straight away.
- [go=node:layers; at=Measured, per batch] Your own network works. Press Run pipeline whenever you want to train it.
:::

The most common error is a **shape mismatch**: one layer gives 256 numbers and the next expects 128. Read the error, find the two sizes, and make them equal.

:::quiz
Q: What does `loss.backward()` do?
- It reverses the order of the data
+ It works out the gradient of every weight
- It undoes the last step
A: That is backpropagation. The step after it, `optimizer.step()`, uses those gradients to change the weights.
:::

:::key
Every network, however large, is trained by the same five lines: predict, measure, clear, trace back, step.
:::
