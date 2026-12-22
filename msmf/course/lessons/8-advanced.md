@part advanced | The wider world and the frontier | src | Methods beyond this app, up to the ideas behind today's largest models.

# classic-models | Trees, forests and neighbours | 12
Neural networks are not always the best choice. For tables of numbers, decision trees often win.

MSMF trains neural networks, so this lesson has no guided steps. The free Python library scikit-learn has everything described here.

## Nearest neighbours

To label a new message, find the 5 most similar ones you already have and let them vote. There is no training at all, but every prediction has to search through the data.

## Decision trees

A tree asks a series of yes or no questions: is the amount over 100? Is the customer new? Each question is chosen to make the groups as **pure** as possible, meaning that each contains mostly one label.

:::eq
name: Gini impurity
math: G = 1 - \sum_{k=1}^{K} p_k^2
plain: impurity = 1 - (share of label 1 × itself + share of label 2 × itself + ...)
words: The chance that two items picked at random from the group have different labels.
example: A group that is half and half has 1 - (0.25 + 0.25) = 0.5. A group with only one label has 1 - 1 = 0.
symbols:
  G = G, the impurity | 0 means every item in the group has the same label.
  p_k = p k, the share of label k | What part of the group has this label.
  K = K, the number of labels | How many different labels there are.
:::

A single tree is easy to read, but overfits easily.

## Many trees together

- A **random forest** trains hundreds of trees, each on a random part of the data, and lets them vote. Their separate mistakes cancel out.
- **Gradient boosting** adds small trees one at a time, each trained on what the others still get wrong. XGBoost, LightGBM and CatBoost are popular versions. For tables of business data, they are often the ones to beat.

Combining several models is called an **ensemble**, and it works with neural networks too.

:::quiz
Q: You have a table with 20 columns of customer figures and 5,000 rows. What do you try first?
- A large transformer
+ Gradient boosted trees, with a linear model as the baseline
- An image network
A: On medium-sized tables, boosted trees are quick to train, need little preparation, and are hard to beat.
:::

:::key
For tables, try boosted trees. For text, images and sound, use neural networks.
:::

# unsupervised | Finding structure without labels | 11
With no right answers to learn from, a model can still find groups and simplify complicated data.

## Clustering with k-means

1. Pick the number of groups, k, and place k centres at random.
2. Give each point to its nearest centre.
3. Move each centre to the average of its points.
4. Repeat steps 2 and 3 until nothing changes.

:::eq
name: What k-means makes small
math: J = \sum_{i=1}^{N} \norm x_i - \mu_{c_i} \norm^2
plain: total = for every point: (distance to its own centre) × (that distance), added up
words: Make the groups tight, so that every point lies close to the centre of its group.
example: Points 1, 2 and 6 with centres 1.5 and 6 give 0.25 + 0.25 + 0 = 0.5.
symbols:
  J = J, the total | Smaller means tighter groups.
  x_i = x i, one point | For example one customer, described by numbers.
  \mu_{c_i} = mu, the centre of its group | The average of all points in the group that point i belongs to.
:::

:::demo clusters | Press Step to assign points and move the centres.

The method always finds k groups, even when there are none. Whether they mean something is for you to judge.

## Fewer dimensions

A customer described by 200 numbers cannot be drawn. **Principal component analysis** (PCA) finds the few directions in which the data varies most, and describes each point using only those. Often 10 directions keep most of the information in 200 columns. Two are enough to draw a picture.

An **autoencoder** is the neural version. It squeezes the data through a narrow layer and learns to rebuild it on the other side. Whatever fits through the narrow part is a compact summary. When it rebuilds something badly, that example is unusual, which makes autoencoders useful for spotting faults and fraud.

:::quiz
Q: k-means with k = 5 gives you 5 groups of customers. What have you proven?
- There are exactly 5 kinds of customer
+ Only that the data can be divided into 5 groups
- That the groups will buy different products
A: It would have given you 8 groups if you had asked for 8. Look inside the groups, and try several values of k.
:::

:::key
Clustering groups similar things, and dimension reduction summarises them. Both suggest ideas that you then have to check.
:::

# language-models | How language models work | 13
A large language model does one thing: it predicts the next token. Everything else follows from doing that very well.

Give it "The parcel arrived" and it returns a probability for every token in its vocabulary: " on" 18%, " yesterday" 9%, " late" 7%, and so on. Pick one, add it to the text, and ask again. That is how it writes.

:::eq
name: The probability of a text
math: P(x_1, \dots, x_n) = \prod_{t=1}^{n} P(x_t \mid x_1, \dots, x_{t-1})
plain: probability of a text = chance of token 1 × chance of token 2 given token 1 × chance of token 3 given the first two × ...
words: Multiply the probability of each token, given everything before it.
example: Three tokens with chances 0.2, 0.5 and 0.1 give 0.2 × 0.5 × 0.1 = 0.01.
symbols:
  P = P, a probability | How likely the model thinks something is.
  x_1 = the first token | A word or a piece of a word.
  x_n = the last token | n is the length of the text.
  x_t = the token at position t | The one being predicted.
  x_{t-1} = the token just before it | The last one that the model may look at.
:::

## Three stages of training

1. **Pretraining.** Predict the next token across a very large amount of text. The model picks up grammar, facts and some reasoning. The loss is the cross-entropy you already know.
2. **Instruction tuning.** Train on examples of questions with good answers, so that it responds helpfully and does not simply continue the text.
3. **Preference tuning.** People or models compare pairs of answers, and the model is adjusted towards the better ones.

## Choosing the next token

- **Temperature** divides the scores before softmax, exactly as in the calibration lesson. Low values make the text predictable, high values make it varied.
- **Top-p** keeps only the most likely tokens that together reach, say, 90%, and picks among those.

## Measuring it: perplexity

:::eq
name: Perplexity
math: \text{PPL} = e^{L}
plain: perplexity = e^(average loss for each token)
words: Between how many equally likely tokens is the model hesitating, on average?
example: An average loss of 2.3 gives e^2.3 = 10: as unsure as choosing between 10 equal options.
symbols:
  \text{PPL} = perplexity | Lower is better. 1 would mean that it always knows the next token.
  L = L, the average loss | Cross-entropy for each token.
:::

## Why it makes things up

The model is trained to produce **likely** text, not true text. Usually the two agree. When it lacks the facts, it still produces something that sounds right. This is called **hallucination**. Giving it reliable sources, and letting it say "I do not know", both help.

:::try
- [go=node:data; at=Generate; do=press; wait=Generator] MSMF can write training examples for you.
- [go=node:data; at=Generator] One of the choices is Local LLM, a language model that runs on your own computer. Always read a sample of what it writes.
:::

:::quiz
Q: You set the temperature close to 0. How does the output change?
+ It becomes nearly the same every time, always choosing the most likely token
- It becomes more creative
- It becomes more truthful
A: Dividing by a tiny number stretches the differences, so the top token gets almost 100%. Predictable does not mean true.
:::

:::key
A language model predicts one token at a time. Its fluency comes from probability, so check its facts.
:::

# adapting-large-models | LoRA, distillation and preferences | 13
Large models are expensive to retrain. These methods adapt them at a fraction of the cost.

## LoRA: train a small add-on

Fine-tuning a model with 7 billion weights means updating all 7 billion. **LoRA** freezes them all and adds a small correction, made from two narrow tables.

:::eq
name: LoRA
math: W' = W + A B
plain: new weights = frozen weights + (a tall narrow table × a short wide table)
words: Only the two small tables are trained. Multiplied together, they are as large as the original table.
example: A table of 4,096 × 4,096 has 16.8 million weights. With rank 8, the two small ones have 2 × 4,096 × 8 = 65,536: about 0.4%.
symbols:
  W' = W prime, the new weights | What the model uses.
  W = W, the original weights | Frozen: they do not change.
  A = A, the tall table | For example 4,096 rows and 8 columns.
  B = B, the wide table | For example 8 rows and 4,096 columns.
:::

This works because adapting to one task usually needs only a simple change. **QLoRA** also stores the frozen weights in 4 bits, so that a large model fits on one graphics card.

## Distillation: a small student learns from a large teacher

The teacher's probabilities hold more information than the labels. "80% refund, 18% delivery, 2% technical" tells the student which labels are easily confused.

:::eq
name: Distillation loss
math: L = \alpha L_{y} + (1 - \alpha) T^2 L_{t}
plain: loss = share × (loss against the true labels) + (1 - share) × temperature squared × (loss against the teacher's probabilities)
words: Learn partly from the right answers and partly from how the teacher sees them.
example: With a share of 0.3, 30% of the attention goes to the labels and 70% to the teacher.
symbols:
  \alpha = alpha, the share | Between 0 and 1.
  L_{y} = the loss on the labels | Ordinary cross-entropy.
  L_{t} = the loss on the teacher | How far the student's probabilities are from the teacher's.
  T = T, the temperature | Softens both sets of probabilities, so that small differences become visible. The T squared keeps the two parts in balance.
:::

A student can be ten times smaller and keep most of the quality. Check the licence first: some model providers do not allow their outputs to be used for training other models.

## Learning from preferences

It is hard to write the perfect answer, but easy to say which of two is better.

- **RLHF** trains a separate **reward model** on those comparisons, and then uses reinforcement learning to raise the reward.
- **DPO** skips the reward model. It raises the probability of the preferred answer relative to the rejected one, directly.

Both can go wrong when the model finds ways to score well without being helpful, such as flattery or needless length. That is called **reward hacking**.

:::quiz
Q: Why is LoRA so much cheaper than full fine-tuning?
- It uses fewer training examples
+ It trains only two small tables for each layer, and leaves the original weights alone
- It removes layers from the model
A: Often less than 1% of the weights are trained, so much less memory is needed for gradients and for the optimiser.
:::

:::key
LoRA adds a small trainable correction, distillation copies a large model into a small one, and preference tuning learns from comparisons.
:::

# retrieval-and-agents | Retrieval, tools and agents | 10
A model only knows what it was trained on. Give it documents and tools, and it can do much more.

## Retrieval-augmented generation

**RAG** combines search with a language model:

1. Cut your documents into passages, and make an embedding of each.
2. When a question arrives, embed it as well.
3. Find the closest passages, using the cosine similarity you already know.
4. Give the question and those passages to the model, and ask it to answer from them and name its sources.

You can update the documents at any time, without training anything.

When it goes wrong, first check **which passages were found**. If the right one is missing, the model never had a chance. Better cutting of the text, or combining word search with embedding search, helps more than a larger model.

## Tools and agents

A model can also be given **tools**: a calculator, a search engine, a database, or MSMF itself. It writes a request, a program carries it out, and the result goes back into the conversation. An **agent** repeats this in a loop: look at the situation, choose an action, see the result, continue until done.

Errors add up in long tasks.

:::eq
name: Success over many steps
math: p^n
plain: chance that all steps succeed = p × p × p × ... (n times)
words: Every step has to succeed, so multiply the chances.
example: 95% for each step over 20 steps gives 0.95 multiplied by itself 20 times, about 36%.
symbols:
  p^n = p to the power n | p multiplied by itself n times.
  p = p, the chance that one step succeeds | Between 0 and 1.
  n = n, the number of steps | How long the task is.
:::

So good agents check their work as they go, and can recover when a step fails.

## Which should you use?

| You need | Use |
|---|---|
| Facts that change often | Retrieval |
| A particular style, or a narrow skill | Fine-tuning |
| A fast, cheap decision among fixed labels | A small classifier, like the ones you built here |
| Several steps with real effects | An agent, with limits and checks |

:::quiz
Q: Your company's prices change weekly. How should an assistant know them?
- Fine-tune the model every week
+ Look them up when a question is asked
- Put them in a longer training run
A: Retrieval always reads the current price, and can show where it came from. Weights are a poor place for facts that change.
:::

:::key
Put facts in documents and skills in weights. Let tools do what they do better than a model.
:::

# reinforcement-learning | Learning by trial and reward | 12
No one shows the program the right move. It tries things, sees what they lead to, and learns to do better.

An **agent** is in a **state** (a position in a game), takes an **action** (a move), and receives a **reward** (a win, or points). Its rule for choosing actions is its **policy**. The difficulty is that a good move may only pay off much later.

## Counting future rewards

:::eq
name: Discounted return
math: G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots
plain: return = reward now + g × next reward + g × g × the one after + ...
words: Add up all the future rewards, but count later ones a little less.
example: Rewards 1, 1 and 1 with a discount of 0.9 give 1 + 0.9 + 0.81 = 2.71.
symbols:
  G = G, the return | What the agent tries to make as large as possible.
  r_1 = the next reward | What it receives right away.
  r_2 = the reward after that | One step later.
  r_3 = the third reward | Two steps later.
  \gamma = gamma, the discount | Between 0 and 1. Close to 1 means patient.
  \gamma^2 = gamma squared | Gamma multiplied by itself, for a reward two steps later.
:::

## Q-learning

**Q-learning** keeps an estimate for every action in every state: how good will things turn out if I do this? After each move, it corrects the estimate.

:::eq
name: Q-learning update
math: Q(s, a) \leftarrow Q(s, a) + \alpha (r + \gamma \max Q(s', a') - Q(s, a))
plain: new estimate = old estimate + step size × (reward + discount × best estimate from the next state - old estimate)
words: Compare what you expected with what you got plus what you now expect. Move the estimate a little towards that.
example: Old estimate 2, reward 1, discount 0.9, best next estimate 3, step size 0.1. The new estimate is 2 + 0.1 × (1 + 2.7 - 2) = 2.17.
symbols:
  Q = Q, the estimated value | How much total reward to expect from this action in this state.
  s = s, the state | The current situation.
  a = a, the action | What the agent does.
  s' = s prime, the next state | The situation after the action.
  a' = a prime, a possible next action | The maximum looks for the best one.
  r = r, the reward | What it received for the action.
  \alpha = alpha, the step size | A learning rate for the estimates.
  \gamma = gamma, the discount | How much future rewards count.
:::

When there are too many states to list, a neural network estimates Q. That is **deep** Q-learning, which learned to play Atari games from the screen.

## Explore or exploit?

If the agent always takes the move that looks best, it never discovers better ones. If it always experiments, it never profits from what it knows. A common compromise is to choose at random 5% of the time.

**Policy gradient** methods adjust the policy directly: make actions that went better than expected more likely. A stable version called PPO is used for robots, and for tuning language models.

:::quiz
Q: A robot vacuum is rewarded for every speck of dust it picks up. What might it learn?
- To clean perfectly
+ To empty its bag and pick up the same dust again
- To switch itself off
A: It maximises the reward you wrote, not the one you meant. Designing rewards is the hardest part.
:::

:::key
Reinforcement learning maximises reward over time. Be careful what you reward.
:::

# generative-models | Making images: GANs, VAEs and diffusion | 11
How can a program produce a picture that nobody has ever taken?

## Three families

- A **variational autoencoder** (VAE) squeezes images into a compact map and learns to rebuild them. Pick a new point on the map, and it draws a new image. The results tend to be a little soft.
- A **generative adversarial network** (GAN) sets two networks against each other. One forges images and the other tries to spot forgeries, so both improve. The images are sharp, but the training is delicate.
- **Diffusion** models learn to remove noise. They are behind many of today's image generators.

## How diffusion works

Take a photo and add a little random noise, again and again, until only noise is left. That direction is easy. Now train a network to go back: given a noisy image, predict the noise that was added.

:::eq
name: Adding noise
math: x_t = \sqrt{a_t} x_0 + \sqrt{1 - a_t} \epsilon
plain: noisy image = root(a) × clean image + root(1 - a) × noise
words: Mix the clean image with random noise. As t grows, a shrinks, and less of the image remains.
example: With a = 0.64, the mix is 0.8 × image + 0.6 × noise. With a = 0.01, it is 0.1 × image + 0.995 × noise.
symbols:
  x_t = the image after t steps | Partly picture, partly noise.
  x_0 = the original image | Without any noise.
  a_t = the share of the picture that is left | Close to 1 at the start and close to 0 at the end.
  \epsilon = epsilon, the noise | A random number for every pixel. Here it is not a tiny constant.
:::

:::eq
name: Diffusion loss
math: L = \norm \epsilon - \hat{\epsilon} \norm^2
plain: loss = squared difference between the real noise and the predicted noise
words: The network looks at a noisy image and guesses the noise. The closer the guess, the lower the loss.
example: It is mean squared error again, the same loss as in regression.
symbols:
  \epsilon = epsilon, the real noise | We know it, because we added it ourselves.
  \hat{\epsilon} = epsilon hat, the predicted noise | The network's guess.
:::

To make an image, start with pure noise and remove a little of the predicted noise, step by step. A text description guides every step, through the attention you already know.

## With great power

These models can copy a person's face or an artist's style. Ask for permission, say when an image is generated, and check the rights of the training data.

:::quiz
Q: What does the network in a diffusion model learn to predict?
- The next pixel
+ The noise that was added to an image
- The title of the image
A: Once it can find the noise, it can remove it. Repeating that turns noise into a picture.
:::

:::key
Diffusion learns to remove noise. Run it backwards from pure noise, and a new image appears.
:::

# scaling | Training at large scale | 12
What changes when a model has billions of weights and needs thousands of processors? Less than you would think.

## Fewer bits while training

**Mixed precision** does most of the calculation with 16 bits instead of 32. It takes half the memory and is often faster. The bf16 format keeps the same range as 32 bits with less detail, so it rarely causes trouble. MSMF uses it on graphics cards that support it.

## When it does not fit

- **Gradient accumulation:** add up the gradients of several small batches before taking a step. It acts like one large batch, but needs less memory.
- **Gradient checkpointing:** do not store all in-between results, and calculate some again when needed. It uses less memory and takes more time.
- **Data parallel:** every processor has a full copy of the model and works on a different part of the batch. Then they average their gradients.
- **Model parallel:** the model itself is divided over several processors.

## Scaling laws

Over a wide range, the loss of a language model falls smoothly and predictably as you add parameters, data and computing power.

:::eq
name: Scaling law
math: L \approx c + a N^{-b}
plain: loss ≈ a floor + a ÷ (parameters to the power b)
words: Every time you multiply the size, the part of the loss above the floor shrinks by the same factor.
example: With b = 0.1, making the model 10 times larger multiplies that part by 10^(-0.1) = 0.79, so it falls by about a fifth.
symbols:
  L = L, the loss | How badly the model predicts the next token.
  N = N, the size | Parameters. Similar laws hold for data and for computing power.
  c = c, the floor | Loss that no model can remove, because language is never fully predictable.
  a = a, a constant | Measured from smaller experiments.
  b = b, the exponent | How fast the loss falls. Usually small, so gains get more and more expensive.
:::

This lets researchers predict a very large model from small ones. It also showed that many early models were too large for the amount of data they saw.

## Mixture of experts

Instead of one large network, build many **experts** and a small **router** that sends each token to only a few of them. The model has many parameters, but each token uses only a small share, so it is cheaper to run.

:::try
- [go=node:trainer; at=Precision] Mixed bf16 uses half the memory for most numbers. Full fp32 is slower, and rarely needed.
- [go=node:layers; at=Check shapes; do=press; wait=Measured, per batch] Measure what one batch really takes.
- [go=node:layers; at=Measured, per batch] Multiply this by the number of batches, and you know how long an epoch takes before you start one.
:::

:::quiz
Q: You need a batch of 64, but only 16 fit in memory. What do you do?
- Give up on a batch of 64
+ Accumulate gradients over 4 batches of 16
- Raise the learning rate four times
A: Adding up 4 lots of 16 gives nearly the same gradient as one batch of 64.
:::

:::key
Large-scale training uses the same loop you know, spread over many processors and squeezed into fewer bits.
:::

# next-steps | Your own project | 10
You have the ideas. The best way to keep them is to build something you care about.

## A plan that works

1. **Write down the decision.** What will be done differently because of the prediction? If nothing, stop here.
2. **Define the labels** in one sentence each, with an example that is just inside and one that is just outside.
3. **Collect 200 examples** and label them yourself. You will discover that your definitions were unclear. Improve them.
4. **Split the data** and run the data checks.
5. **Train the linear baseline.** Write down its score and its interval.
6. **Read 50 mistakes** and sort them by cause.
7. **Fix the most common cause.** Usually that is the data.
8. **Only then** try larger models, and keep one only if it wins on the same rows by more than luck.
9. **Set gates and golden tests.** Fill in the model card.
10. **Release, watch, repeat.**

## Common mistakes, and where to look again

| What you see | Likely cause | Lesson |
|---|---|---|
| Loss does not fall | Learning rate too low or too high | Walking downhill |
| Great on train, poor on dev | Memorising | Overfitting and underfitting |
| Too good to be true | Leaked answers or duplicates | Train, dev and test |
| Good score, useless in practice | Test data unlike real data | Releasing and watching a model |
| One label is always missed | Too few examples of it | Rare labels |
| Scores change from run to run | Luck of the seed, small test set | Skill or luck? |

## Reading further

You can now follow most introductory papers. Start with "Attention Is All You Need", the 2017 paper that introduced the transformer. You know every part of its main diagram. Skip whatever you do not understand at first, and come back to it.

:::try
- [at=Pipelines; do=press; wait=New pipeline] Your own project gets its own pipeline. Open the list.
- [at=New pipeline; do=press] Make a new, empty one. Your practice project stays where it is.
- [go=node:data; at=Where the data comes from] Choose where your examples come from: your own files, rows you write yourself, generated examples, or a public dataset. The rest is what you have practised.
:::

:::quiz
Q: You have one free week to improve a model that has 200 training examples. What is the best use of it?
- Trying ten network designs
+ Labelling more examples and reading the mistakes
- Running a sweep of 500 trials
A: With 200 examples, the data is almost certainly what holds the model back.
:::

:::key
Start with a clear decision, a small careful dataset and a simple baseline. Everything else is improvement.
:::
