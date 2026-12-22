@part ship | Tuning and shipping | export | Finding better settings, guarding quality, and putting a model to work.

# tuning | Finding good settings: sweeps | 10
Weights are learned. Settings such as the learning rate are chosen by you, and a sweep can choose them better.

The model learns its **parameters**. You choose the **hyperparameters**: learning rate, width, dropout, batch size and so on. There are three ways to search for good ones:

- **Grid search** tries every combination. With 5 settings and 5 values each, that is 5 × 5 × 5 × 5 × 5 = 3,125 runs.
- **Random search** tries random combinations. It is surprisingly good, because usually only one or two settings matter, and it tries a new value of those every time.
- **Guided search** uses the results so far to decide what to try next. MSMF does this with a library called Optuna, which also stops weak trials early.

## Search on the right scale

For the learning rate, the step from 0.0001 to 0.001 matters as much as the step from 0.001 to 0.01. So search on a **log scale**, where each multiplication by 10 covers the same distance.

## What to tune first

1. The learning rate. Always.
2. The size of the model.
3. Dropout and weight decay, if you see overfitting.
4. The rest rarely matters much.

Remember the lesson on splits: a sweep chooses by the **dev** set. After 100 trials, the best dev score is partly luck, so confirm the winner with several seeds, and only then look at the test score.

:::try
- [go=node:layers; at=Dense network; check=cfg:model.template=mlp] Choose the Dense network family.
- [go=node:trainer; at=Tune hyperparameters; check=node:trainer] In the Trainer block, scroll down to Tune hyperparameters and press Choose what to search. The first layer's units and the learning rate are already in the list.
- [go=node:trainer; at=Trials; check=run] Start the trials. Each one is a normal run, one after another, so this takes a minute or two.
- [go=tab:jobs; check=tab:jobs] In the Jobs tab, open the finished sweep. It lists every trial and, when enough of them finish, which settings mattered most.
- [go=node:layers; at=Linear; check=cfg:model.template=linear] Set the model family back to Linear.
:::

:::quiz
Q: You have time for 20 runs and 4 settings to explore. What works best?
- Grid search
+ Random or guided search
- Changing one setting at a time
A: A grid of 4 settings with only 2 values each already takes 16 runs, and tries just two learning rates. Random and guided search try 20.
:::

:::key
Tune the learning rate first, on a log scale, and judge by the dev set.
:::

# guarding-quality | Gates and golden tests | 8
Decide what "good enough" means before you see the score. Afterwards, it is too tempting to move the line.

A **gate** is a pass mark that every run must meet. For example:

- macro F1 on test is at least 0.80
- recall of *refund* is at least 0.85
- one prediction takes at most 5 milliseconds

A **golden test** is a specific input with an answer that must never be wrong. For a hospital, "I have chest pain" must be urgent, whatever the overall score is. Averages can hide a mistake like that, and golden tests cannot.

Golden tests also catch **regressions**: a new version with a better overall score that breaks something that used to work.

:::try
- [go=node:trainer; at=Learning rate; check=cfg:train.lr=0.01] In the Trainer block, make sure that the learning rate is 0.01.
- [go=node:evaluator; at=Add a gate; check=node:evaluator] In the Evaluator block, press Add a gate. Set macro_f1 on the test set to at least 0.70.
- [go=node:evaluator; at=Add a golden test] Add a golden test: "I want my money back" must be refund.
- [at=Run pipeline; check=run] Run the pipeline. Both results appear in the Evaluator block.
:::

:::quiz
Q: The new model scores 2 points higher overall, but fails a golden test. What do you do?
- Ship it, the average is better
+ Hold it back and find out why
- Delete the golden test
A: You decided beforehand that this answer must never be wrong. That decision is worth more than 2 points.
:::

:::key
Gates guard the averages. Golden tests guard the answers that must never fail.
:::

# export | Making it small and portable | 11
A trained model is a file of numbers. Exporting it lets other programs use it, without Python.

**ONNX** is a common format for neural networks. A model saved as ONNX runs in C#, C++, Java, Python or a web browser, using a small program called a runtime.

## Fewer bits for each number

During training, weights are usually stored with 32 bits (4 bytes) each. **Quantisation** stores them with fewer. With 8 bits there are only 256 different values, so each weight is rounded to the nearest one.

:::eq
name: Quantisation to whole numbers
math: q = \lfloor w / s \rceil , \hat{w} = q \times s
plain: stored number = round(weight ÷ scale), and weight used later = stored number × scale
words: Divide by a scale so that every weight fits between -127 and 127, and round it. Multiply back when you need it.
example: The largest weight is 2.54, so the scale is 2.54 ÷ 127 = 0.02. A weight of 0.731 becomes round(36.55) = 37, which is used as 0.74. The error is 0.009.
symbols:
  q = q, the stored number | A whole number between -127 and 127. It takes one byte.
  w = w, the original weight | Stored in 4 bytes.
  s = s, the scale | One number shared by a whole group of weights.
  \hat{w} = w hat, the restored weight | Close to the original, but not exactly the same.
:::

:::demo quantise | Reduce the number of bits and watch the smooth curve turn into stairs.

The result is about four times smaller, and often faster on an ordinary processor. Accuracy usually drops very little, but always measure it. Large language models are often squeezed down to 4 bits.

:::try
- [go=node:export; check=node:export] Open the Export block. Tick ONNX and ONNX INT8, and press Export. MSMF checks that the exported model gives the same answers as the original.
- [go=node:export] Compare the two file sizes. A linear model is tiny already, so the difference is easier to see with a Dense network.
:::

:::quiz
Q: A model has 100 million parameters. About how large is it with 8 bits for each?
+ 100 MB
- 400 MB
- 800 MB
A: 8 bits is 1 byte, so 100 million bytes, or about 100 MB. With 32 bits it would be 400 MB.
:::

:::key
Export for portability, quantise for size and speed, and always check the answers afterwards.
:::

# in-the-world | Releasing and watching a model | 10
The day you release a model is the day it starts to go out of date.

## Release like software

Keep every version, know which one is live, and be able to go back. MSMF names a finished run as a version of a model, with a stage: **candidate** while you check it, **production** when it is in use, **archived** afterwards.

## The world moves

- **Data drift:** the inputs change. Customers start writing about a product that did not exist during training.
- **Concept drift:** the right answer changes. A new policy means that broken items are now handled by the technical team.

Keep watching: how confident is the model, how often does each label come up, and how often do people correct it? Label a small fresh sample every month and score it. When the score drops, add the new examples and train again.

## Say what it is not for

A **model card** describes what a model does, what it was trained on, how it scores and where it fails. Fill it in honestly. Someone will use your model for something you did not intend, and the card is your chance to warn them.

Ask these questions before you release:

- Who is affected when it is wrong, and can they object?
- Does it work equally well for every group? Check the slices.
- Did the people in the training data agree to this use?
- Does a person check the decisions that matter?

:::try
- [go=tab:releases; check=tab:releases] Open the Releases tab. You can name a finished run as version 1 of a model and roll back later.
- [go=tab:card; check=tab:card] Open the Model card tab. MSMF fills in the scores and the data. The intended use and the limits are for you to write.
:::

:::quiz
Q: A model worked well for a year and then slowly got worse, though nobody changed it. What is the likely reason?
- Its weights wore out
+ The messages people send have changed
- The computer became slower
A: Weights do not change by themselves. The world did, so the training data no longer looks like today's.
:::

:::key
Version every release, watch for drift, and write down what the model is not for.
:::

# working-with-agents | Building models with an AI agent | 8
Everything you have done by clicking, an AI agent can do by calling a tool. You can also share the work.

MSMF offers its functions to AI agents through **MCP**, the Model Context Protocol. An agent can write data, change a pipeline, start training, read the report, fix labels and release a model. It sees the same workspace as you: what it changes appears on your canvas, and what you change is visible to it.

## Good ways to share the work

- **You** decide what the labels mean, which mistakes are serious, and whether the result is fair.
- **The agent** tries variations, reads hundreds of errors, writes missing examples and keeps notes.

## Working well together

Describe the goal and the limits, and not just the next click: "Raise the recall of refund to 90% without letting overall accuracy fall below 78%. Choose with dev only." Add gates, so that both of you work towards the same pass marks.

Then check the results as you would check a colleague's. Read a sample of any data that the agent wrote. Compare runs row by row. Ask how a score was measured.

:::try
- [go=tab:activity; check=tab:activity] Open the Activity tab. Every change is listed with who made it, a person or an agent.
- [go=tab:workspace; check=tab:workspace] In the Workspace tab, Restrict agents limits what agents may do. It is off, so that you and they have equal rights.
:::

:::quiz
Q: An agent reports 96% accuracy, up from 79%. What do you check first?
- Nothing, celebrate
+ Whether test rows or leaked answers got into the training data
- Whether it used the largest model
A: A sudden large jump is more often a leak than a breakthrough. This applies equally to people.
:::

:::key
Give an agent a goal, limits and gates. Then verify its results like anyone else's.
:::
