@part start | First ideas | src | What machine learning is, what data looks like, and your first trained model.

# what-is-ml | What machine learning is | 8
A computer program normally follows rules a person wrote. A machine learning model works out its own rules from examples.

Imagine sorting customer messages into four trays: refund, delivery, technical and praise. You could write rules: if the message contains "money back", put it in refund. That works until someone writes "I was charged twice". You add a rule. Then someone misspells "charged". The list of rules never ends.

Machine learning turns the job around. You collect messages that people have already sorted, and show them to a program. The program adjusts itself until its answers match the people's answers. What comes out is a **model**: a program whose behaviour was learned, not written.

## Three words you will meet everywhere

- **Data** is the collection of examples.
- **Training** is the process of adjusting the model until it fits those examples.
- **Prediction** is using the finished model on something new.

The goal is never to do well on the examples you already have. You know those answers. The goal is **generalisation**: doing well on messages nobody has sorted yet.

## When it is the wrong tool

If a short rule solves the problem, write the rule. It is cheaper, faster and easier to explain. Machine learning earns its place when the rules are too many or too fuzzy to write down, and when you have examples of the right answer.

:::try
- [go=node:data] The Data source block holds the examples. This is the practice project: 1,760 made-up customer messages.
- [go=node:layers] This block is the model, the part that learns. Every other block prepares something for it or checks its work.
- [go=node:evaluator] The Evaluator block tests the finished model on messages it has never seen.
:::

:::quiz
Q: You want to work out VAT at a fixed rate on every invoice. Should you use machine learning?
- Yes, because there are many invoices
+ No, because one short rule gives the exact answer
- Yes, because it involves numbers
A: The rule is known and exact. A model could only learn to imitate it, with mistakes.
:::

:::key
A model is a program that learned its rules from examples. It is judged on examples it has not seen.
:::

# data-and-labels | Rows, inputs and labels | 9
Before anything can learn, you have to say what goes in and what should come out.

Picture a spreadsheet. Each **row** is one example. Each **column** is one kind of information about it.

| text | label | channel |
|---|---|---|
| where is my parcel | delivery | email |
| I was charged twice | refund | chat |
| I love the lamp | praise | phone |

- The **input** is what the model may look at. Here it is `text`. Another name for it is a feature column.
- The **label** (or **target**) is the right answer you want the model to give. Here it is `label`.
- A **slice** is a column you do not train on, but want scores for. With `channel` as the slice, you can see whether the model is worse on phone messages than on email.

In mathematics, the input is written $x$ and the right answer is written $y$. The model's own answer is $\hat{y}$, said "y hat". The hat means it is an estimate. All of machine learning is about making $\hat{y}$ close to $y$.

## The labels decide everything

A model learns to copy whoever wrote the labels, including their mistakes. If two people disagree about where "it arrived broken" belongs, the model receives mixed signals and can never be right every time. An hour spent making labels consistent often helps more than a week of tuning.

## Watch for answers hidden in the inputs

Suppose you add a column called `refund_date`. It is only filled in for refunds. The model would score almost perfectly and be useless, because a new message has no refund date yet. This is called **leakage**. For every input, ask: will I really know this at the moment I need the prediction?

:::try
- [go=node:fields; at=Role of text] The Field map gives every column a role. `text` is the input: what the model reads.
- [go=node:fields; at=Role of label] `label` is what the model has to predict.
- [go=node:fields; at=Role of channel] `channel` is a slice. The model does not read it. It is used later to compare the score for email, chat and phone.
- [go=tab:data] Read a few messages, and try to guess the label before you look at it. Some messages mention two subjects, and those are harder.
:::

:::quiz
Q: You are predicting whether a customer will cancel next month. Which column would leak the answer?
- How long they have been a customer
- How many times they contacted support last month
+ The reason they gave on the cancellation form
A: That form is only filled in after they cancel. When you need the prediction, it does not exist.
:::

:::key
Inputs are what the model sees, and the label is what it should answer. Anything you will not know at prediction time must stay out of the inputs.
:::

# kinds-of-learning | The kinds of learning | 9
Most practical projects are one of a few types. Knowing yours tells you how to build it and how to score it.

## Learning from right answers: supervised learning

You have inputs and correct answers. This is what this app does, and it covers most everyday uses. It has three common forms:

- **Classification** picks one label from a list: refund, delivery, technical or praise.
- **Multi-label classification** can pick several at once, or none: a film can be both a comedy and a romance.
- **Regression** predicts a number: a price, a temperature, a waiting time.

## Learning without answers: unsupervised learning

You have inputs but no labels. The program looks for structure by itself, for example groups of similar customers. It can show you patterns, but it cannot know which patterns you care about.

## Learning from the data itself: self-supervised learning

The program makes its own answers out of raw data. Hide a word in a sentence and ask the model to guess it: the hidden word is the answer. No person has to label anything, so a model can learn from billions of sentences. Large language models start this way.

## Learning by trying: reinforcement learning

The program acts, receives a reward or a penalty, and gradually finds better ways to act. It suits games, robots and control problems.

You will meet the last three again near the end of the course. Until then, everything is supervised.

:::try
- [go=node:output; at=Task] The task here is Classification, because the answer is one of a few labels. If the answer were a number, it would say Regression.
- [go=node:output; at=Output units] There are 4 output units, one for each label.
- [go=node:fields; at=Task] MSMF works the task out from your label column. If it ever guesses wrong, this is where you correct it.
:::

:::quiz
Q: You want to predict how many minutes a delivery will take. What kind of task is it?
- Classification
+ Regression
- Multi-label classification
A: The answer is a number on a scale, and being off by 2 minutes is better than being off by 20. Classification would treat both as equally wrong.
:::

:::key
Pick from a list: classification. Pick several: multi-label. Predict a number: regression.
:::

# reading-maths | How to read the maths | 12
Mathematical symbols are shorthand. Once you can read about ten of them, most equations in this field open up.

Every equation in this course is shown three ways: in symbols, in plain algebra, and in words with a worked example. Point at any symbol, or tap it, to see what it means. You never need the symbols to follow a lesson, but they are worth learning because every other book uses them.

## A list of numbers

A computer cannot read "where is my parcel", so we will turn it into a list of numbers. A list of numbers is called a **vector**. We write the whole list as $x$, and one item from it as $x_i$. The small $i$ is a pointer: $x_1$ is the first item and $x_2$ is the second.

A table of numbers, with rows and columns, is called a **matrix**. A block of numbers with any number of dimensions is called a **tensor**.

## Adding up a list

The big symbol $\sum$ means "add up". Below it is where to start, and above it is where to stop.

:::eq
name: Adding up a list
math: \sum_{i=1}^{3} x_i
plain: x1 + x2 + x3
words: Start with the first number and add each one until you reach the third.
example: If the list is 2, 5, 1 then the sum is 2 + 5 + 1 = 8.
symbols:
  x_i = x i, one number in the list | The small i says which one: x1 is the first, x2 is the second.
:::

## Multiply matching pairs, then add

This one operation does most of the work inside every neural network. It is called the **dot product**. Take two lists of the same length, multiply the first items together, then the second items, and so on. Then add the results.

:::eq
name: Dot product
math: w \cdot x = \sum_{i=1}^{n} w_i x_i
plain: (w1 × x1) + (w2 × x2) + (w3 × x3) + ...
words: Multiply matching items of the two lists and add everything up. The result is a single number.
example: A shopping bill is a dot product. Prices 3, 2, 5 and amounts 2, 4, 1 give (3 × 2) + (2 × 4) + (5 × 1) = 6 + 8 + 5 = 19.
symbols:
  w = w, a list of numbers | Here the prices. In a model, these are the weights.
  x = x, another list of numbers | Here the amounts. In a model, this is the input.
  w_i = w i, one number from the first list | The small i says which one.
  x_i = x i, one number from the second list | The one in the same position as w i.
  n = n, the length | How many numbers are in each list.
:::

## Powers, e and logarithms

- $x^2$ means $x \times x$. Squaring makes every number positive, and makes big numbers much bigger.
- $e$ is a fixed number, about 2.718. Raising $e$ to a power turns any number, even a negative one, into a positive one.
- $\log$ undoes that. It asks "e to what power gives this number?" The log of 1 is 0. The log of 0.5 is about -0.69, and the log of 0.01 is about -4.6. The smaller the number, the more negative the log.

:::quiz
Q: What is the dot product of (1, 0, 2) and (4, 9, 3)?
- 19
+ 10
- 16
A: (1 × 4) + (0 × 9) + (2 × 3) = 4 + 0 + 6 = 10. The zero switches the 9 off completely, which is exactly how a model ignores a word that is not in the message.
:::

:::key
A dot product multiplies matching pairs and adds them up. It is the sentence that every neural network is written in.
:::

# first-model | Train your first model | 10
You know enough to train a model now. Do it first, and learn afterwards what happened inside.

You are going to train the simplest model there is. It gives every word a score for each of the four labels, adds up the scores of the words in a message, and picks the label with the highest total. Words like "parcel" will end up with a high score for delivery. Nobody tells it that: it finds out from 1,200 examples.

## What to look for

While it trains, two charts move:

- **Loss** measures how wrong the model is. It should fall.
- **Dev macro F1** is a score on messages the model does not train on. It should rise, then level off.

When it finishes, the Evaluation tab shows **accuracy** on the test messages: the share it got right.

There are four labels, so guessing at random gets about 25%. Anything well above that has been learned from the examples.

:::try
setup: train.lr=0.001
- [go=node:trainer; at=Learning rate; do=set:train.lr=0.01] The learning rate is how big a step the model takes each time it corrects itself. Change it to 0.01.
- [at=Run pipeline; do=run] Now train the model. It takes a few seconds once it starts.
- [go=tab:training; at=Loss] The loss measures how wrong the model is. Both lines fall, quickly at first and then slowly.
- [go=tab:evaluation; at=Accuracy] Accuracy on messages the model never saw should be about 77%.
- [go=tab:evaluation; at=Baseline] The baseline is what a model that learned nothing would score. Yours is far above it.
- [go=node:export; at=Inputs to predict; do=fill:my parcel is broken] Now use your model. Type a message of your own.
- [go=node:export; at=Predict; do=press; wait=Predictions] Ask the model for its answer.
- [go=node:export; at=Predictions] This is the label the model chose, and how sure it is.
:::

:::quiz
Q: The model gets 77% of test messages right. What does that tell you?
- It will get exactly 77% of all future messages right
+ On messages like these, expect roughly three in four to be right
- It has memorised 77% of the training messages
A: The test score estimates performance on similar messages. It is an estimate, and it only holds while new messages resemble the test ones.
:::

:::key
Training is: show examples, measure the error, adjust, repeat. You have just done it.
:::
