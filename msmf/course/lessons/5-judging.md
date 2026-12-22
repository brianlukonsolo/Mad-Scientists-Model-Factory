@part judge | Judging a model honestly | eval | Scores, doubt and mistakes: finding out what a model can really do.

# accuracy | Accuracy, baselines and confusion | 9
A score means nothing until you know what a model that learned nothing would get.

**Accuracy** is the share of answers that are right.

:::eq
name: Accuracy
math: \text{accuracy} = \frac{c}{N}
plain: accuracy = right answers ÷ all answers
words: Count the right answers and divide by the total.
example: 245 right out of 320 is 245 ÷ 320 = 0.766, or 76.6%.
symbols:
  \text{accuracy} = accuracy | A share between 0 and 1, usually shown as a percentage.
  c = c, the right answers | How many predictions match the label.
  N = N, all answers | How many examples were scored.
:::

Is 95% good? Suppose that 95 of every 100 emails are not spam. A "model" that always says "not spam" scores 95% and catches nothing. That is why you need a **baseline**: the score of the simplest possible answer, such as always choosing the most common label. If your model does not beat it, it has learned nothing useful.

## The confusion matrix

Accuracy says how often the model is wrong. The **confusion matrix** says how. Each row is a true label, each column is a predicted one, and each cell counts messages.

- Numbers on the **diagonal** are right answers.
- Everything else is a mistake, and its position says which one. A large number in row *refund*, column *delivery* means that refunds are often taken for deliveries.

Look for the largest number off the diagonal. It is usually the most valuable thing to fix.

:::try
needs: run
- [go=tab:evaluation; at=Accuracy] This is the share of test messages that the model got right.
- [go=tab:evaluation; at=Baseline] Always compare it with the baseline.
- [go=tab:evaluation; at=Confusion] Find the largest number off the diagonal. Which two labels does the model mix up most?
:::

:::quiz
Q: 99% of transactions are honest. A fraud model has 99% accuracy. What do you know?
- It is excellent
+ Very little, because always answering "honest" scores the same
- It catches 99% of fraud
A: Its accuracy equals the baseline. You need to know how much fraud it catches, which is the next lesson.
:::

:::key
Always compare with the baseline, and read the confusion matrix to see how the model fails.
:::

# precision-recall | Precision, recall and F1 | 11
There are two ways to be wrong, and they rarely cost the same.

Take one label, say *refund*. The model can fail in two ways: it can call something a refund that is not (a **false positive**), or miss a real refund (a **false negative**).

- **Precision** asks: of the messages it called refund, how many really were?
- **Recall** asks: of the real refunds, how many did it find?

:::eq
name: Precision and recall
math: P = \frac{\text{TP}}{\text{TP} + \text{FP}} , R = \frac{\text{TP}}{\text{TP} + \text{FN}}
plain: precision = right alarms ÷ all alarms, and recall = found ÷ all there were to find
words: Precision punishes false alarms. Recall punishes misses.
example: The model flags 50 messages as refund and 40 are right. There were 80 real refunds. Precision is 40 ÷ 50 = 80%, and recall is 40 ÷ 80 = 50%.
symbols:
  P = P, the precision | How trustworthy an alarm is.
  R = R, the recall | How much of the real thing was found.
  \text{TP} = true positives | Messages it called refund that are refunds.
  \text{FP} = false positives | Messages it called refund that are not: false alarms.
  \text{FN} = false negatives | Real refunds that it missed.
:::

Which one matters more depends on the cost. A smoke alarm needs recall: a false alarm is annoying, but a miss is a disaster. A spam filter needs precision: losing a real email is worse than seeing one advert.

You can usually trade one for the other. If the model only speaks up when it is very sure, precision rises and recall falls.

## F1: one number for both

:::eq
name: F1 score
math: F_1 = 2 \times \frac{P \times R}{P + R}
plain: F1 = 2 × precision × recall ÷ (precision + recall)
words: A kind of average that stays close to the lower of the two.
example: Precision 80% and recall 50% give 2 × 0.4 ÷ 1.3 = 0.615, or 61.5%. An ordinary average would say 65%.
symbols:
  F_1 = F1 | High only when precision and recall are both high.
  P = P, the precision | Right alarms divided by all alarms.
  R = R, the recall | Found divided by all there were to find.
:::

With several labels, you get an F1 for each. **Macro F1** is their plain average, so a rare label counts as much as a common one. **Micro F1** counts every single decision once, so common labels dominate. MSMF picks the best epoch by macro F1 on the dev set.

:::try
needs: run
- [go=tab:evaluation; at=Per label] The weakest label is at the top. Is its problem precision or recall?
:::

:::quiz
Q: A cancer screening test must not miss a sick patient. Which number should be as high as possible?
- Precision
+ Recall
- Accuracy
A: Recall counts how many of the sick patients are found. False alarms can be sorted out with a second test.
:::

:::key
Precision: can I trust an alarm? Recall: did it find them all? F1 needs both.
:::

# calibration | Confidence you can trust | 12
When a model says it is 90% sure, it should be right about 9 times in 10. Often it is not.

A model whose confidence matches reality is **calibrated**. Weather forecasters are judged this way: of all the days with a 70% chance of rain, it should rain on about 70%.

Neural networks tend to be **overconfident**. They were trained to push the loss down, and the loss keeps falling as confidence goes up, long after the answers have stopped improving.

## Measuring it

Sort the predictions into groups by confidence: 50 to 60%, 60 to 70%, and so on. In each group, compare the average confidence with the actual accuracy. The average gap is the **expected calibration error**.

:::eq
name: Expected calibration error
math: \text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} |a_b - c_b|
plain: ECE = for each group: (its share of the rows) × (gap between accuracy and confidence), added up
words: Average the gap between how sure the model is and how often it is right. Larger groups count more.
example: Half the rows have 90% confidence and 80% accuracy. The other half has 60% and 60%. So ECE = (0.5 × 0.10) + (0.5 × 0) = 5%.
symbols:
  \text{ECE} = expected calibration error | 0 is perfect. A few percent is good.
  b = b, one group | A group of predictions with similar confidence.
  B = B, the number of groups | Ten in the MSMF report.
  n_b = n b, rows in the group | How many predictions fell in it.
  N = N, all rows | The number of predictions in total.
  a_b = a b, the accuracy in the group | How often those predictions were right.
  c_b = c b, the confidence in the group | How sure the model was, on average.
:::

## Fixing it with a temperature

There is a surprisingly simple repair: divide all the scores by one number, the **temperature**, before softmax. Above 1, it softens the probabilities. The order of the labels stays the same, so accuracy does not change. MSMF finds the best temperature using the dev set.

:::eq
name: Temperature scaling
math: p = \softmax(z / T)
plain: probabilities = softmax(every score ÷ temperature)
words: Shrinking the scores brings them closer together, so the model sounds less sure.
example: Scores 4 and 1 give 95% and 5%. With temperature 2, they become 2 and 0.5, which give 82% and 18%.
symbols:
  p = p, the probabilities | One for each label.
  z = z, the scores | The raw scores from the last layer.
  T = T, the temperature | Above 1 softens, below 1 sharpens, and 1 changes nothing.
:::

## Knowing when to ask

Once confidence can be trusted, you can use it. Set a threshold: above it the model answers, below it a person decides. Raising the threshold makes the answers more reliable, but there are fewer of them.

:::demo threshold | Move the threshold. Fewer answers, but better ones.

:::try
needs: run
- [go=tab:evaluation; at=Calibration] The closer the line is to the dashed diagonal, the more honest the confidence.
- [go=tab:evaluation; at=Answer or ask] This shows the accuracy you get when the model answers only the messages it is surest about.
- [go=node:evaluator; at=Confidence to answer; do=set:evaluate.threshold=0.8] Set your own threshold. At 0.8, the model asks for help whenever it is less than 80% sure.
:::

:::quiz
Q: A model says 99% on 200 messages, and 150 of them are right. What is it?
- Underconfident
+ Overconfident
- Well calibrated
A: It is right 75% of the time while claiming 99%. A temperature above 1 would bring its confidence down.
:::

:::key
Calibrated confidence matches how often the model is right. That is what makes a threshold meaningful.
:::

# uncertainty | Skill or luck? | 12
Two models score 78% and 80%. Is the second one better? Often you cannot say.

## The test set is a sample

A different 320 messages would give a slightly different score. The **95% confidence interval** says how much the score could move.

:::eq
name: 95% interval for accuracy, rule of thumb
math: a \pm 1.96 \sqrt{\frac{a (1 - a)}{N}}
plain: accuracy ± 1.96 × square root of (accuracy × (1 - accuracy) ÷ rows)
words: The more test rows you have, the narrower the range.
example: 77% on 320 rows: the root of 0.77 × 0.23 ÷ 320 is 0.0235. Times 1.96 that is 0.046, so the range is about 72% to 82%.
symbols:
  a = a, the accuracy | As a share, so 77% is 0.77.
  N = N, the test rows | How many examples were scored.
:::

To halve the interval you need four times as many test rows, because of the square root.

MSMF works out its intervals with a method that suits any score, called the **bootstrap**. It draws thousands of random samples from your test results, scores each, and reports the range that holds the middle 95%.

## Training has luck in it too

The starting weights and the order of the batches are random. They come from a **seed**. Change it, and the score shifts by a point or two. So do not celebrate a gain of half a point from a single run.

Train with several seeds and look at the average and the spread. If the gain is larger than the spread, it is probably real.

## Compare on the same rows

When two models are tested on the same messages, look only at the rows where they **disagree**. If A is right on 30 of those and B on 10, A is very likely better, even if the overall scores look close. This is called a **paired** comparison, and it is far more sensitive than comparing two intervals.

:::try
- [go=node:trainer; at=Seeds] A seed decides the random choices in training. Three seeds means training the same settings three times.
- [go=node:trainer; at=Train 3 times; do=job] Start the three runs. They train one after another.
- [go=node:trainer; at=Check the score holds] Here is the average, and the spread around it. A difference smaller than the spread may be luck.
- [go=tab:runs; at=Compare run; do=press] Now compare two runs row by row. Tick the first one.
- [go=tab:runs; at=Compare run; do=press; wait=Comparison] Tick a second one.
- [go=tab:runs; at=Comparison] MSMF says whether the difference could be chance.
:::

:::quiz
Q: Run A scores 80.1% and run B 80.6%, with different seeds and 300 test rows. What do you conclude?
- B is better
- A is better
+ You cannot tell them apart
A: With 300 rows, the interval is about ±4.5 points. Half a point is well within luck.
:::

:::key
Every score has a range. Repeat with other seeds, and compare models on the same rows.
:::

# regression-scores | Scoring numbers | 9
When the answer is a number, "right or wrong" makes no sense. What matters is how far off you are.

:::eq
name: Mean absolute error
math: \text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|
plain: MAE = average of the size of each error
words: On average, how far off is the prediction? The answer is in the same units as the target.
example: Errors of 2, -3 and 1 minutes have sizes 2, 3 and 1, so the MAE is 2 minutes.
symbols:
  \text{MAE} = mean absolute error | The typical miss, in the target's own units.
  y_i = y i, the true value | The right answer for example i.
  \hat{y}_i = y hat i, the prediction | The model's answer for example i.
:::

:::eq
name: Root mean squared error
math: \text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}
plain: RMSE = square root of the average squared error
words: Like the MAE, but large misses count extra.
example: Errors 2, -3 and 1 give squares 4, 9 and 1, which average 4.67. The square root is 2.16.
symbols:
  \text{RMSE} = root mean squared error | Never smaller than the MAE. If it is much larger, a few predictions are far off.
  y_i = y i, the true value | The right answer for example i.
  \hat{y}_i = y hat i, the prediction | The model's answer for example i.
:::

:::eq
name: R squared
math: R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}
plain: R² = 1 - (the model's squared errors ÷ the squared errors of always guessing the average)
words: How much better is the model than always answering the average?
example: If the model's squared errors total 20 and the average guess totals 100, then R² = 1 - 0.2 = 0.8.
symbols:
  R^2 = R squared | 1 is perfect, 0 is no better than the average, and below 0 is worse than the average.
  y_i = y i, the true value | The right answer for example i.
  \hat{y}_i = y hat i, the prediction | The model's answer for example i.
  \bar{y} = y bar, the average | The average of all the true values.
:::

Report the MAE to people, because it is easy to picture: "usually within 2 minutes". Check the RMSE for rare, large misses, and R² to see whether the model beats a plain guess.

:::quiz
Q: The MAE is 3 and the RMSE is 15. What does that suggest?
- All errors are about the same size
+ Most errors are small, but a few are very large
- The model is perfect
A: Squaring magnifies the big misses. A wide gap between the two means there are outliers worth looking at.
:::

:::key
MAE is the typical miss, RMSE is sensitive to large ones, and R² compares with guessing the average.
:::

# errors-and-data | Reading mistakes and fixing data | 11
The fastest way to a better model is usually to read what it got wrong.

Scores tell you how many mistakes there are. Reading 50 of them tells you **why**. Sort each into one of these:

- **The label is wrong.** The model is right and the data is not. Fix the data.
- **The example is ambiguous.** Two people would disagree. Define the labels more clearly, or let the model ask.
- **A kind of example is missing.** The model has never seen this phrasing. Collect or write more like it.
- **The input lacks information.** Nobody could answer from this text alone. Add another input.
- **The model is too simple.** It cannot see the pattern, such as word order. Try another family.

Start with the **confident** mistakes. When a model is 95% sure and still wrong, the label is often the one that is wrong.

## Look at slices

An overall score can hide a group that is served badly. A speech system with 92% overall might get 97% for one accent and 70% for another. Score every group that matters separately. That is a question of fairness as well as quality.

:::try
needs: run
- [go=tab:errors; at=Evaluation set; do=pick:dev] Look at the mistakes on the dev set. A few of its labels are wrong on purpose.
- [go=tab:errors] The most confident mistakes are at the top. When the model is very sure and still marked wrong, suspect the label.
- [go=tab:errors; at=Label of; do=change:refund|delivery|technical|praise] Read the first message, then type the label that you think is right.
- [go=tab:errors; at=Save as a new version; do=press; wait=!Save as a new version] Save your correction. MSMF keeps the old version of the data too.
- [go=tab:evaluation; at=By channel] Slices show whether the model is weaker for one group. Compare email, chat and phone.
:::

:::quiz
Q: You read 50 mistakes, and 20 of them turn out to have wrong labels. What should you do first?
- Try a larger model
+ Correct the labels, and check the training data for the same problem
- Raise the learning rate
A: A larger model would only learn the wrong labels more faithfully.
:::

:::key
Read the mistakes, starting with the confident ones. Better data beats a cleverer model more often than not.
:::

# imbalance | Rare labels | 9
Often the label you care about most is the one you have the fewest examples of.

Suppose 970 messages are normal and 30 are urgent. The model can reach 97% accuracy by never saying "urgent". The loss barely notices 30 rows among 1,000.

## Give rare labels a louder voice

Multiply the loss of each example by a **class weight**, so that every label adds the same total.

:::eq
name: Balanced class weight
math: w_k = \frac{N}{K \times n_k}
plain: weight of a label = all rows ÷ (number of labels × rows with that label)
words: The rarer the label, the larger its weight.
example: With 1,000 rows and 2 labels, urgent (30 rows) gets 1000 ÷ 60 = 16.7, and normal (970 rows) gets 1000 ÷ 1940 = 0.52.
symbols:
  w_k = w k, the weight of label k | How much each of its mistakes counts.
  N = N, all rows | The training examples in total.
  K = K, the number of labels | Two in this example.
  n_k = n k, the rows with label k | How many training examples have this label.
:::

Extreme weights make training unstable, so MSMF limits them to 10.

## Other remedies

- **Collect more** of the rare kind. This is the best fix when it is possible.
- **Move the threshold.** Flag urgent at 20% instead of 50%, and accept more false alarms.
- **Score it properly.** Use macro F1, or the recall of the rare label, and not accuracy.

Class weights have a price: the model now believes that rare labels are more common than they are, so its raw probabilities lean towards them.

:::try
- [go=node:output; at=Balance rare labels] This is on by default. The practice labels are equally common, so it changes nothing here. In real data, it often matters.
:::

:::quiz
Q: One label has 5 examples out of 10,000. What helps most?
- A class weight of 1,000
+ Finding more examples of it
- A deeper network
A: Five examples cannot show what a label looks like. Weighting them heavily makes the model memorise those five.
:::

:::key
Weight rare labels up, judge them by their own recall, and collect more of them if you can.
:::
