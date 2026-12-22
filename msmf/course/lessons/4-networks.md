@part networks | Neural networks | layer | Layers, bends and the tricks that make deep networks trainable.

# hidden-layers | Hidden layers and size | 11
One layer can only add up evidence. Layers in between let a model combine evidence.

A linear model scores each word on its own. It cannot learn "'late' is bad, unless it comes with 'never'", because that depends on two words **together**. A **hidden layer** solves this. Its neurons learn useful in-between signals, such as "sounds like a complaint" or "mentions post", and the next layer decides from those.

It is called hidden because you never see its values: they are neither the input nor the answer. A network of stacked layers like this is a **multi-layer perceptron**, or MLP. In MSMF it is called a Dense network. When there are several layers, people call it **deep** learning.

:::eq
name: One hidden layer
math: h = f(W x + b)
plain: hidden values = bend(weights × inputs + biases)
words: Every hidden neuron takes its own weighted sum of all the inputs. Then a bending function f is applied to each result.
example: With 3 inputs and 2 hidden neurons, W is a table of 2 rows and 3 columns, so 6 weights, plus 2 biases.
symbols:
  h = h, the hidden values | One number from each hidden neuron. They become the input of the next layer.
  f = f, the activation function | A simple curve that bends the result. The next lesson explains why it is needed.
  W = W, the weight table | A capital letter means a whole table (matrix): one row of weights for each neuron.
  b = b, the biases | One starting value for each neuron.
:::

## Width, depth and file size

**Width** is the number of neurons (units) in a layer. **Depth** is the number of layers. Both make a model larger, but not equally.

:::eq
name: Parameters in a layer
math: P = n_{in} \times n_{out} + n_{out}
plain: parameters = (inputs × units) + units
words: Every unit has one weight for each input, plus one bias.
example: 684 inputs into 512 units is 684 × 512 + 512 = 350,720 parameters. At 4 bytes each, that is about 1.4 MB.
symbols:
  P = P, the parameters | How many numbers this layer has to learn.
  n_{in} = inputs | How many numbers come into the layer.
  n_{out} = units | How many neurons the layer has.
:::

:::demo size | Change the width and depth, and see where the size comes from.

The first hidden layer is usually the largest, because it connects to every input feature. Doubling two neighbouring layers makes the weights between them four times as many.

Bigger is not always better. On the practice data, a network with half a million parameters scores 78%, only a point or so above the linear model with 2,740. When the pattern is simple or the data is scarce, extra size has nothing to learn from.

:::try
setup: train.lr=0.0003; train.batch_size=128; train.epochs=20; train.patience=3
- [go=node:layers; at=Dense network; do=set:model.template=mlp] Switch to a network with hidden layers.
- [go=node:layers; at=Layer 1 units; do=set:model.hidden.0.units=1024] Units is the width of a layer. Double the width of the first one, from 512 to 1024.
- [go=node:layers; at=Trainable parameters] The count roughly doubled, because every input connects to every unit of the first layer.
- [go=node:layers; at=Layer 3 units; do=set:model.hidden.2.units=256] Now double the last hidden layer, from 128 to 256.
- [go=node:layers; at=Trainable parameters] This time the count hardly moved. The first layer matters far more.
- [at=Run pipeline; do=run] Train the network.
- [go=tab:runs] Compare the test score of this run with your linear one. Was the larger model worth it?
:::

:::quiz
Q: A layer has 100 inputs and 50 units. How many parameters does it have?
- 150
- 5,000
+ 5,050
A: 100 × 50 = 5,000 weights, plus one bias for each of the 50 units.
:::

:::key
Hidden layers combine evidence. Size grows with inputs times units, so the widest connection dominates.
:::

# activations | Activation functions | 8
Without a bend between them, a hundred layers can do no more than one.

If you double a number and then triple it, you could have multiplied by six once. Layers work the same way: a weighted sum of weighted sums is just another weighted sum. To gain anything from depth, there must be something **non-linear** in between. That is the **activation function**.

:::eq
name: ReLU
math: \relu(z) = \max(0, z)
plain: relu(z) = z if z is above 0, otherwise 0
words: Let positive numbers through unchanged and turn negative ones into zero.
example: relu(3) = 3 and relu(-2) = 0.
:::

It looks too simple to matter, but it lets a neuron be **off** for some inputs and **on** for others. Thousands of these little hinges can approximate almost any shape.

:::demo activation | Compare the curves. Move the input to see each output.

- **ReLU** is fast and dependable. Its weakness: a neuron that always receives negative values outputs zero forever, and stops learning.
- **GELU** and **SiLU** are smooth versions that let slightly negative values through. Most modern language models use one of these or a close relative.
- **Tanh** squeezes everything to between -1 and 1. In deep networks its flat ends make the slope vanish, so learning slows down.

GELU is the default in MSMF, and there is rarely a reason to change it. The choice between ReLU, GELU and SiLU usually makes less difference than the learning rate.

:::try
setup: model.template=mlp
- [go=node:layers; at=Layer 1 activation; do=set:model.hidden.0.activation=relu] Each layer has its own activation function. Change the first one from GELU to ReLU.
- [go=node:layers; at=Trainable parameters] The number of parameters did not change. An activation function has nothing to learn.
:::

:::quiz
Q: Why put an activation function between two layers?
- To make training faster
+ Because without it, the two layers act as a single one
- To keep the weights positive
A: Weighted sums of weighted sums collapse into one weighted sum. The bend is what gives depth its power.
:::

:::key
Activations add the bend that makes depth worth having.
:::

# backprop | Backpropagation: sharing out the blame | 12
A network has thousands of weights. Backpropagation works out how much each one contributed to the error.

Suppose a cake turns out too sweet. You trace it back: too much icing, because the bowl was overfilled, because the measuring cup was wrong. Each step passes part of the blame backwards. **Backpropagation** does this for a network.

1. **Forward pass.** Push an example through the layers and get a prediction.
2. **Loss.** Measure how wrong it is.
3. **Backward pass.** Move from the last layer to the first, and work out how the loss would change if each weight moved a little.
4. **Update.** Take a gradient descent step on every weight.

## The rule behind it

If a weight affects a score, and the score affects the loss, then the effect of the weight on the loss is the two effects multiplied. This is the **chain rule**.

:::eq
name: Chain rule
math: \frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \times \frac{\partial z}{\partial w}
plain: effect of weight on loss = (effect of score on loss) × (effect of weight on score)
words: Multiply the effects along the path from the weight to the loss.
example: If nudging the weight up by 1 raises the score by 3, and raising the score by 1 lowers the loss by 2, then nudging the weight changes the loss by 3 × -2 = -6. So the weight should go up.
symbols:
  \partial = a small change | Read each fraction as: how much the top changes when you nudge the bottom.
  L = L, the loss | How wrong the model is.
  w = w, one weight | The one we want to improve.
  z = z, the score in between | The weight changes the score, and the score changes the loss.
:::

For one neuron, $\frac{\partial z}{\partial w}$ is simply the input $x$, since $z = w x + b$. So a weight only gets blamed when its input was active. The weight of "parcel" does not change when a message does not contain the word.

## When the signal fades or explodes

In a deep network, the blame is multiplied once for every layer. If each factor is 0.5, then after 20 layers only about 0.000001 is left: the **vanishing gradient**. The first layers learn nothing. If each factor is 2, it grows to a million: the **exploding gradient**. The next two lessons are largely about preventing both.

Tools such as PyTorch do all this for you, exactly and automatically. The name for it is **automatic differentiation**. You describe the forward pass, and the backward pass is derived.

:::quiz
Q: A word does not appear in a message, so its input is 0. What happens to its weight for that example?
+ Nothing, its gradient is 0
- It is increased
- It is set to 0
A: The gradient of a weight is multiplied by its input. Zero input, zero blame, no change.
:::

:::key
Backpropagation passes the error backwards, multiplying effects along the way, so every weight knows which way to move.
:::

# normalisation | Normalisation and skip connections | 10
Two simple tricks made it practical to train networks with hundreds of layers.

## Keeping values in a sensible range

As numbers pass through many layers, they can drift: larger and larger, or closer and closer to zero. Every layer then has to keep adapting to a moving input. **Normalisation** re-centres the values between layers, so that each layer receives numbers with an average near 0 and a spread near 1.

:::eq
name: Layer normalisation
math: x' = \gamma \frac{x - \mu}{\sigma + \epsilon} + \beta
plain: new value = gamma × (value - average) ÷ (spread + a tiny number) + beta
words: Standardise the values, then let the network choose its own scale and starting point.
example: Values 2, 4, 6 have average 4 and spread 1.63. They become -1.22, 0 and 1.22, before gamma and beta.
symbols:
  x' = x prime, the new value | The value after normalising.
  x = x, one value inside the layer | The output of one neuron for one example.
  \mu = mu, the average | The average of this layer's values.
  \sigma = sigma, the spread | The typical distance from that average.
  \gamma = gamma, a learned scale | Lets the network stretch the values again if that helps.
  \beta = beta, a learned shift | Lets the network move the values up or down.
  \epsilon = epsilon, a tiny number | Prevents dividing by zero.
:::

The formula is the same for both common kinds. They differ in what they average over:

- **Layer norm** looks across the neurons for **one example**. It works for any batch size. Language models use it, or a close relative.
- **Batch norm** looks at one neuron across **all examples in the batch**. It is common in image networks, and becomes unreliable with small batches.

The benefits are faster training, tolerance for higher learning rates, and fewer failed runs.

## Skip connections

A **skip connection**, or residual connection, adds a layer's input to its output.

:::eq
name: Skip connection
math: y = x + F(x)
plain: output = input + what the layer adds
words: The layer only has to learn what to change. If it has nothing to add, it can output zero and let the input pass.
example: Input 5, and the layer adds 0.2. The output is 5.2.
symbols:
  y = y, the output | What the next layer receives.
  x = x, the input | What came in, passed along untouched.
  F(x) = F of x, the layer's own result | The change that the layer proposes.
  F = F, the layer | Its weights, normalisation and activation together.
:::

This also gives the blame a direct road back to the first layers, so it does not fade. Networks with 100 layers became trainable this way, and every large language model uses it.

:::try
setup: model.template=mlp
- [go=node:layers; at=Normalization] Layer norm is the default. Without any, networks of 6 or more layers often train slowly or become unstable.
- [go=node:layers; at=Constant; do=set:model.hidden.1.units=512] Skip connections only work between layers of equal width, so make every layer the same width.
- [go=node:layers; at=Skip connections; do=set:model.residual=true] Now turn them on.
:::

:::quiz
Q: You train with a batch size of 4. Which normalisation is safer?
- Batch norm
+ Layer norm
- They are the same
A: An average over 4 examples is very noisy. Layer norm never looks across the batch, so its size does not matter.
:::

:::key
Normalisation keeps values in range. Skip connections keep the learning signal alive.
:::

# regularisation | Regularisation: preventing memorising | 10
A set of techniques makes memorising harder, so that the model has to find real patterns.

## Dropout

During training, switch off a random share of the neurons at every step. The network cannot rely on any single neuron, so it spreads its knowledge out. At prediction time, all of them are on.

A dropout of 0.1 switches off 10%. Typical values are 0.1 to 0.5. Use more when the network is large and the data is small.

## Weight decay

Large weights mean that a tiny change in the input swings the answer. **Weight decay** pulls every weight gently towards zero at each step, so a weight stays large only if the data keeps pushing for it.

:::eq
name: Weight decay
math: w \leftarrow w - \eta \lambda w
plain: new weight = old weight - (learning rate × decay × old weight)
words: Shrink each weight by a tiny percentage at every step.
example: With weight 2, learning rate 0.01 and decay 0.01, each step removes 0.0002. Over thousands of steps, unused weights fade.
symbols:
  \lambda = lambda, the decay strength | Larger means a stronger pull towards zero. 0.01 is a common start.
:::

## Label smoothing

Instead of telling the model that the answer is 100% refund, say that it is 90% refund with the remaining 10% shared among all labels. The model stops chasing impossible certainty. It also helps when some labels are wrong.

## The best regulariser is more data

Everything above works around having too few examples. New examples, or sensible variations of existing ones (**data augmentation**), usually help more. Photos can be flipped and cropped. Text is harder to vary safely, because one changed word can change the label.

:::try
setup: train.lr=0.0003; train.batch_size=128; train.epochs=20; train.patience=3; model.template=mlp
- [go=node:layers; at=Layer 1 dropout; do=set:model.hidden.0.dropout=0.4] Switch off 40% of the first layer's units at random in every step.
- [go=node:trainer; at=Weight decay] Weight decay pulls every weight a little towards zero.
- [go=node:output; at=Label smoothing] Label smoothing stops the model from aiming for 100% certainty.
- [at=Run pipeline; do=run] Train it.
- [go=tab:training; at=Loss] Look at the gap between the train and dev lines. More dropout usually narrows it.
:::

:::quiz
Q: You raise dropout from 0.1 to 0.8, and both train and dev scores get worse. Why?
- The model is overfitting more
+ The model is now underfitting, because too much is switched off
- Dropout only works on images
A: Regularisation trades memorising for simplicity. Too much of it leaves the model unable to learn even the training data.
:::

:::key
Dropout, weight decay and label smoothing all make memorising harder. Add them when you see a gap, not by habit.
:::

# optimisers | Smarter steps: AdamW and schedules | 11
Plain gradient descent uses one step size for everything. Modern optimisers adapt it.

## Momentum: remember where you were going

A ball rolling downhill does not stop at each bump. **Momentum** keeps a running average of recent gradients and steps in that direction, so random wobbles cancel out and steady trends build up.

## Adam: a step size for each weight

Some weights see large, frequent gradients, others tiny, rare ones. **Adam** tracks both the average gradient and its typical size, and divides one by the other. Every weight gets steps of a similar, sensible size.

:::eq
name: Adam
math: w \leftarrow w - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
plain: new weight = old weight - learning rate × (average gradient ÷ (typical gradient size + a tiny number))
words: Step in the average direction, scaled by how large this weight's gradients usually are.
example: One weight has gradients around 100 and another around 0.01. After dividing by their own typical size, both take steps of about one learning rate.
symbols:
  \hat{m} = m hat, the average gradient | A running average of recent slopes. This is the momentum part.
  \hat{v} = v hat, the average squared gradient | A running average of the squared slopes. Its square root is their typical size.
  \epsilon = epsilon, a tiny number | Prevents dividing by zero.
:::

**AdamW** is Adam with weight decay done properly, as a separate step. MSMF uses AdamW for every model, and it is the usual choice for language models too.

## Schedules: big steps first, small steps last

A single learning rate is a compromise. A **schedule** changes it during training:

- **Warm-up:** start near zero and rise during the first few percent. Early gradients are wild, so tread carefully.
- **Cosine decay:** then lower it smoothly along a curve, so that the model can settle.

:::eq
name: Cosine decay
math: \eta_t = \eta \times \frac{1 + \cos(\pi t / T)}{2}
plain: rate now = top rate × (1 + cosine(pi × steps done ÷ all steps)) ÷ 2
words: Start at the full rate, fall slowly, then faster, then slowly again until it is almost zero.
example: Halfway, the cosine is 0, so the rate is half of the top rate. MSMF stops falling at 5% of the top rate instead of zero.
symbols:
  \eta_t = the learning rate at step t | The size of the steps right now.
  \eta = eta, the top learning rate | The value you set in the Trainer block.
  t = t, the steps done | Counted from the end of the warm-up.
  T = T, all steps | How many steps there are in total.
:::

:::demo schedule | Change the warm-up and the top rate to see the whole journey.

## Gradient clipping

Now and then a strange batch gives an enormous gradient that would throw the model off course. **Clipping** shortens any gradient longer than a limit, keeping its direction. MSMF clips at a length of 1.

:::try
- [go=node:trainer; at=Warm-up share] 0.05 means that the learning rate climbs during the first 5% of the steps, and then slowly falls.
:::

:::quiz
Q: Why begin training with a warm-up?
- To save electricity
+ Because early gradients are unreliable, and big steps could do damage
- To load the data into memory
A: At the start the weights are random, or fresh from another task. Small first steps keep the model from being thrown somewhere it cannot recover from.
:::

:::key
AdamW gives each weight its own step size. Warm up, then decay.
:::
