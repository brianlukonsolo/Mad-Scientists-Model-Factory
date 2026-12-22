@part learn | How a model learns | train | Weights, probabilities, loss and the downhill walk that every model takes.

# neuron | One neuron: a weighted sum | 10
A neuron is a small calculator. It multiplies each input by a weight, adds them up, and adds a starting value.

Suppose you are deciding whether to take an umbrella. You look at how cloudy it is and how windy it is. Clouds matter a lot, so you give them a large **weight**. Wind matters a little, so it gets a small one. You also have a general habit: some people carry an umbrella unless the sky is clear. That starting lean is the **bias**.

:::eq
name: A neuron
math: z = \sum_{i=1}^{n} w_i x_i + b
plain: z = (w1 × x1) + (w2 × x2) + ... + b
words: Multiply every input by its weight, add up the results, then add the bias.
example: Clouds 0.8 with weight 3, wind 0.5 with weight 1, bias -2. So z = (3 × 0.8) + (1 × 0.5) - 2 = 2.4 + 0.5 - 2 = 0.9.
symbols:
  z = z, the score | The neuron's result. Bigger means a stronger yes.
  w_i = w i, one weight | How strongly input number i counts. A negative weight counts against.
  x_i = x i, one input | One of the numbers that describe the example.
  n = n, the number of inputs | How many numbers describe one example.
:::

:::demo neuron | Move the inputs and the weights. The bar shows the score.

- A **positive** weight pushes the score up when the input is large.
- A **negative** weight pushes it down.
- A weight of **zero** ignores that input.

The weights and the bias together are the model's **parameters**. Learning means finding good values for them. When people say a model has 7 billion parameters, they are counting these numbers.

## From one neuron to a linear model

The model you trained has one neuron for each label, all reading the same input. That is a **layer** of four neurons, and the whole model is called a **linear model**. With 684 words and phrases as inputs and 4 labels, it has 684 × 4 weights plus 4 biases, which is 2,740 parameters.

:::try
- [go=node:layers; at=Trainable parameters] This counts every weight and bias in the model. Before a run it is an upper limit, because the number of different words is not known yet.
:::

:::quiz
Q: A neuron has weights 2 and -1, bias 0.5, and receives inputs 1 and 3. What is its score?
- 5.5
+ -0.5
- 1.5
A: (2 × 1) + (-1 × 3) + 0.5 = 2 - 3 + 0.5 = -0.5.
:::

:::key
A neuron is a dot product plus a bias. Its weights are what the model learns.
:::

# softmax | From scores to probabilities | 9
Raw scores are hard to read. Softmax turns them into percentages that add up to 100.

After the last layer, the model has one score for each label. These raw scores are called **logits**. They might be 2.0 for delivery, 1.0 for refund, 0.1 for technical and -1.0 for praise. Delivery wins, but by how much? We want probabilities: numbers between 0 and 1 that add up to 1.

:::eq
name: Softmax
math: p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
plain: probability of label k = e^(score of k) ÷ (e^(score 1) + e^(score 2) + ... for all labels)
words: Raise e to the power of each score, which makes every number positive. Then divide each one by the total, so they add up to 1.
example: Scores 2.0, 1.0, 0.1, -1.0 become 7.39, 2.72, 1.11, 0.37. They total 11.58. Dividing gives 64%, 23%, 10% and 3%.
symbols:
  p_k = p k, the probability of label k | Between 0 and 1. All of them add up to 1.
  z_k = z k, the score of label k | The raw number from the last layer.
  z_j = z j, the score of label j | j steps through every label, to build the total.
  K = K, the number of labels | Four in the practice project.
:::

:::demo softmax | Move the scores and watch how the probabilities share out 100%.

Notice two things as you play. Only the **differences** between the scores matter: add 5 to all of them and nothing changes. And raising one score takes probability away from all the others, because the total is always 100%.

## When there are only two choices, or several can be true

For a single yes or no, one score is enough. The **sigmoid** squeezes it to between 0 and 1. In multi-label tasks, every label gets its own sigmoid, so several can be likely at once.

:::eq
name: Sigmoid
math: \sigma(z) = \frac{1}{1 + e^{-z}}
plain: sigmoid(z) = 1 ÷ (1 + e^(-z))
words: A score of 0 gives 50%. Large positive scores approach 100%, and large negative ones approach 0%.
example: For z = 2, e^(-2) is 0.135, so the result is 1 ÷ 1.135 = 0.88, or 88%.
:::

:::try
needs: run
- [go=node:export; at=Labels to show; do=pick:4] Ask to see all 4 labels instead of the top 3.
- [go=node:export; at=Inputs to predict; do=fill:it arrived but it does not work] Type a vague message, one that could belong to two labels.
- [go=node:export; at=Predict; do=press; wait=Predictions] Ask the model for its answer.
- [go=node:export; at=Predictions] The four percentages are the softmax output. They add up to 100%, give or take the rounding.
:::

:::quiz
Q: The scores for three labels are 3, 3 and 3. What does softmax give?
- 100% each
- 3% each
+ 33.3% each
A: Equal scores share the total equally, whatever the scores are.
:::

:::key
Softmax makes every score positive and divides by the total. The result reads as a set of probabilities.
:::

# loss | Measuring how wrong the model is | 11
To improve, the model needs one number that says how wrong it is. That number is the loss.

Accuracy sounds like the obvious choice, but it only counts right and wrong. If the model moves from 10% sure of the right answer to 45% sure, it has clearly improved, and accuracy may not move at all. Training needs a measure that rewards every small step.

## For labels: cross-entropy

Look only at the probability the model gave to the **correct** label. Take its logarithm and flip the sign.

:::eq
name: Cross-entropy loss, one example
math: L = -\log(p_y)
plain: loss = -log(probability given to the right label)
words: If the model was sure and right, the loss is near 0. If it gave the right answer very little chance, the loss is large.
example: 90% on the right label gives 0.11. 50% gives 0.69. 1% gives 4.6.
symbols:
  p_y = p y, the probability of the right label | y is the correct label, so this is how much the model believed the truth.
:::

The shape of this curve matters. Being **confidently wrong** costs far more than being unsure. That pushes the model to be honest about doubt.

With four labels, a model that knows nothing gives each one 25%, and its loss is $-\log(0.25)$, about 1.39. If your loss starts near that value, all is well. If it stays there, nothing is being learned.

The loss of a whole set is the average over its examples:

:::eq
name: Average loss
math: L = \frac{1}{N} \sum_{i=1}^{N} L_i
plain: average loss = (loss 1 + loss 2 + ... + loss N) ÷ N
words: Add up the loss of every example and divide by how many there are.
example: Losses 0.1, 0.7 and 2.2 average to 3.0 ÷ 3 = 1.0.
symbols:
  L_i = L i, the loss of example i | How wrong the model was on that one example.
:::

## For numbers: mean squared error

:::eq
name: Mean squared error
math: L = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2
plain: loss = average of (true value - predicted value) × (true value - predicted value)
words: Take each error, square it so that it is always positive, and average them.
example: Errors of 1, -2 and 3 become 1, 4 and 9, which average to 4.67.
symbols:
  y_i = y i, the true value | The right answer for example i.
  \hat{y}_i = y hat i, the prediction | The model's answer for example i.
:::

Squaring makes one big miss worse than several small ones: an error of 10 costs 100, but ten errors of 1 cost only 10 in total.

:::try
needs: run
- [go=node:output; at=Loss] This is the loss that MSMF picked for your task.
- [go=tab:training; at=Epochs] Read the Train loss column from top to bottom. It falls with each pass over the data.
:::

:::quiz
Q: Two models are both right on a message. One gave the right label 51%, the other 99%. Which has the lower loss?
- They are equal, because both are right
+ The one that gave 99%
- The one that gave 51%, because it is more modest
A: The loss of 99% is about 0.01, and of 51% about 0.67. Loss rewards justified confidence, while accuracy sees no difference.
:::

:::key
The loss is a single number for "how wrong". Training is nothing more than making it smaller.
:::

# gradient-descent | Walking downhill | 12
The model improves by taking many small steps in the direction that lowers the loss.

Imagine standing on a hillside in thick fog. You want to reach the valley. You cannot see it, but you can feel which way the ground slopes under your feet. So you take a step downhill, feel again, and repeat.

That is **gradient descent**. Your position is the current set of weights. Your height is the loss. The slope is the **gradient**: for each weight, it tells you how much the loss would rise if you increased that weight a little.

:::eq
name: Gradient descent
math: w \leftarrow w - \eta \frac{\partial L}{\partial w}
plain: new weight = old weight - learning rate × slope
words: Find which way is uphill, then take a step the other way. The learning rate sets the size of the step.
example: A weight of 0.50 with a slope of 2 and a learning rate of 0.1 becomes 0.50 - (0.1 × 2) = 0.30.
symbols:
  \partial = partial derivative | Read the whole fraction as: how much the loss changes when you nudge this one weight.
:::

The minus sign is the whole trick. If the slope is positive, increasing the weight makes things worse, so we decrease it. If the slope is negative, we increase it.

:::demo descent | Choose a learning rate and press Step. Too small crawls, too large jumps over the valley.

## The learning rate

This is the most important setting in all of training.

- **Too small:** each step is tiny. The model may run out of time long before it reaches the valley. The loss falls slowly and never gets low.
- **Too large:** the steps jump over the valley and can land higher than they started. The loss bounces around or shoots up.
- **About right:** the loss falls fast, then settles.

Good values depend on the model. Roughly 0.001 to 0.01 suits a linear model, 0.0003 a network of dense layers, and 0.00003 a large pretrained model. You will often see these written as 3e-4, which means 3 with the decimal point moved four places to the left: 0.0003.

:::try
- [go=node:trainer; at=Learning rate; do=set:train.lr=0.00001] Make the learning rate far too small on purpose: a thousand times smaller.
- [at=Run pipeline; do=run] Train with the tiny steps.
- [go=tab:training; at=Loss] The loss barely moves from where it started, about 1.39. The model needed more steps, or larger ones.
- [go=tab:evaluation; at=Accuracy] Test accuracy ends near 33%, hardly better than guessing.
- [go=node:trainer; at=Learning rate; do=set:train.lr=0.01] Put the learning rate back to 0.01.
:::

:::quiz
Q: Your loss jumps up and down and then becomes infinite. What do you try first?
- Raise the learning rate
+ Lower the learning rate
- Train for more epochs
A: The steps are too big and overshoot the valley. Divide the learning rate by 3 or 10 and run again.
:::

:::key
The gradient points uphill, so the model steps the other way. The learning rate is the size of the step.
:::

# batches-epochs | Batches and epochs | 8
The model does not study all the data before each step. It takes a small handful, adjusts, and takes the next.

Working out the slope from every example before each step would be accurate but slow. Working it out from a single example would be fast but erratic. The usual answer is in between: a **batch** of perhaps 32 to 256 examples.

- A **step** (or iteration) is one adjustment of the weights, using one batch.
- An **epoch** is one full pass over all the training data.

:::eq
name: Steps in one epoch
math: \text{steps} = \frac{N}{B}
plain: steps = training examples ÷ batch size, rounded up
words: Deal the examples into batches. Each batch gives one step.
example: 1,200 messages in batches of 32 give 37.5, so 38 steps for each epoch. Over 15 epochs that is 570 steps.
symbols:
  \text{steps} = steps | How many times the weights change during one pass over the data.
  N = N, the training rows | How many examples the model studies.
  B = B, the batch size | How many examples it looks at before each adjustment.
:::

The examples are shuffled before every epoch, so that the batches differ each time. That is where the word **stochastic**, meaning random, comes from in "stochastic gradient descent", or SGD.

## Choosing a batch size

- A **small** batch gives more steps and noisier ones. The noise can help the model escape poor solutions, but training is slower.
- A **large** batch uses the graphics card better and gives smoother steps, but fewer of them. If you double the batch, you often need a higher learning rate to match.
- The limit is **memory**. If you see an "out of memory" error, halve the batch size first.

:::try
- [go=node:trainer; at=Batch size] The model reads 32 messages, then takes one step.
- [go=node:trainer; at=Most epochs] It goes through all the data at most 15 times. With 1,200 training rows and a batch of 32, how many steps happen in one epoch?
- [at=Check shapes; do=press; wait=Measured, per batch] Check shapes sends one batch through the model without training anything.
- [go=node:layers; at=Measured, per batch] This is how long one batch took on your computer.
:::

:::quiz
Q: You have 10,000 examples and a batch size of 100. How many steps are there in 3 epochs?
- 100
+ 300
- 30,000
A: 10,000 ÷ 100 = 100 steps for each epoch, and 3 epochs make 300.
:::

:::key
One batch gives one step. One pass over all the data is one epoch.
:::

# splits | Train, dev and test | 11
A student who has seen the exam paper proves nothing. Models are the same, so some data is kept hidden.

Split your data into three parts, each with its own job:

- **Train** (often about 80%) is what the model studies.
- **Dev**, also called validation (about 10%), is for making choices: which epoch was best, which settings work.
- **Test** (about 10%) is the final exam. You look at it once you have finished choosing.

Why two hidden sets? Each time you pick the best of several models using the dev set, you pick partly by luck. After fifty experiments, your dev score is flattering. The test set has had no part in any choice, so its score is still honest. If you start choosing by the test score, it becomes a second dev set, and you have no honest number left.

## Ways a split can go wrong

- **Duplicates.** The same message in both train and test lets the model pass by memory.
- **Groups.** Ten photos of one patient, spread across train and test, let the model recognise the patient instead of the disease. Keep each group together. In MSMF, give that column the **group** role.
- **Time.** If you predict the future, test on the newest data. A random split would let the model peek at tomorrow.
- **Tiny or missing labels.** If a label has only three examples in the test set, its score is mostly luck.

:::try
- [go=node:split] The practice data has 1,200 train, 240 dev and 320 test rows. Here the files decide the split.
- [go=node:split; at=Run checks; do=press; wait=Run checks again] MSMF can look for test rows that repeat training rows, groups that leak across, and rare labels.
- [go=node:split; at=Data checks] Read the results. Pass means that nothing needs fixing.
:::

## When data is scarce: cross-validation

With only a few hundred rows, a single dev set is too small to trust. **Cross-validation** cuts the train and dev data into, say, five equal folds. It trains five models, each with a different fold as its dev set, and averages the scores. It costs five times as much and gives a steadier answer. You will use it in the lesson on luck.

:::quiz
Q: You try 40 settings, choose the one with the best test score, and report that score. What is wrong?
- Nothing, the test set is meant for this
+ The score is too optimistic, because you chose by it
- You should have used the training score
A: Out of 40 tries, the winner is partly the luckiest. Choose with the dev set, then report the test score of the one you chose.
:::

:::key
Learn from train, choose with dev, and report test. Never choose with test.
:::

# overfitting | Overfitting and underfitting | 10
A model can learn too little, or it can learn the examples by heart. Both fail on new data.

Think of preparing for a test. One student barely opens the book: that is **underfitting**. Another memorises every practice answer without understanding any, and is lost when the questions change: that is **overfitting**. You want the student in between.

:::demo overfit | Move the slider to give the curve more freedom. It hugs the training dots, then loses the hidden pattern.

## How to tell which one you have

Compare the loss on train with the loss on dev.

| Train loss | Dev loss | Meaning | Try |
|---|---|---|---|
| High | High | Underfitting | A bigger model, a higher learning rate, more epochs, better inputs |
| Low | Low | Good fit | Stop here |
| Low | High, or rising | Overfitting | More data, dropout, weight decay, a smaller model, fewer epochs |

The distance between the two is the **generalisation gap**. Some gap is normal.

## Early stopping

During training, the dev score usually improves, levels off, then gets worse as the model starts memorising. So we keep the weights from the best epoch and stop when nothing has improved for a while. The number of epochs we wait is called **patience**. MSMF always does both.

## Two kinds of error

Textbooks use the words **bias** and **variance**. Bias, in this sense, is error from a model too simple for the pattern. Variance is error from a model that changes too much with the particular examples it saw. Making a model more flexible lowers the first and raises the second. (This bias has nothing to do with the bias $b$ inside a neuron.)

:::try
setup: train.lr=0.0003; train.batch_size=128; train.epochs=20; train.patience=3
- [go=node:layers; at=Dense network; do=set:model.template=mlp] Switch from the linear model to a network with hidden layers.
- [go=node:layers; at=Large; do=set:model.hidden.0.units=1024] Pick the largest preset. That is about 1.4 million parameters for 1,200 messages, so it has plenty of room to memorise.
- [at=Run pipeline; do=run] Train it.
- [go=tab:training; at=Loss] The train loss keeps falling towards zero, while the dev loss levels off and may rise. That gap is overfitting.
- [go=tab:training; at=Epochs] The last row marked best is the version MSMF keeps, so the later memorising does no harm.
:::

:::quiz
Q: Train accuracy is 99% and dev accuracy is 71%. What is happening?
- Underfitting
+ Overfitting
- The learning rate is too low
A: The model does very well on what it studied and much worse on what it did not, so it has memorised.
:::

:::key
Watch the gap between train and dev. Falling train loss with rising dev loss means memorising.
:::
