# cnet (Implementation of a Linear classifier and a ConvNet in C)
### Sick of PyTorch's Module class hiding everything.

## 1. Forward Pass.
- computed a simple dot product between X (input tensor) and W (weight matrix) + b.
- computed a softmax function to turn those values to probabilities.
- computed a cross entropy loss for each input.


### some learning i got from this section -
- Every row of the X is a input and every column is some feature of it.
- Each column of a row in the class scores tensor is a class score given to each feature of a single input X[i].
- Each column of a row in the `prob` tensor (after softmax is applied) gives class score probabilities for each feature.
- Apply cross entropy loss function to compute the total loss.

and this is the forward pass completed.

## 2. Backward Pass.
would write in later.


## 3. Testing model on a spiral dataset.
### Model is getting stucked at a accuracy of 53% let;s move to ReLU and see.
```bash
~/Documents/deeplearning/cnet main *
❯ gcc main.c tensor.c forward.c backward.c train.c spiral.c -o a -lm && ./a
Weight tensor: 
0.004450	-0.004351	-0.006371	
0.003119	-0.007354	-0.003278	

pass 1). Cross Entropy loss: 1.218569	Model's Accuracy: 33.333332
pass 101). Cross Entropy loss: 0.741795	Model's Accuracy: 51.666668
pass 201). Cross Entropy loss: 0.736938	Model's Accuracy: 52.333332
pass 301). Cross Entropy loss: 0.736538	Model's Accuracy: 52.333332
pass 401). Cross Entropy loss: 0.736496	Model's Accuracy: 52.333332
pass 501). Cross Entropy loss: 0.736491	Model's Accuracy: 52.333332
pass 601). Cross Entropy loss: 0.736491	Model's Accuracy: 52.666668
pass 701). Cross Entropy loss: 0.736491	Model's Accuracy: 52.666668
pass 801). Cross Entropy loss: 0.736491	Model's Accuracy: 52.666668
pass 901). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1001). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1101). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1201). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1301). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1401). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1501). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1601). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1701). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1801). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
pass 1901). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
```
### introducing a hidden layer ReLU.
Forward pass - [X.W1 + b1] => pre => relu => h => [h.W2 + b2] => scores => probs => cross entropy loss.
Backward pas - just come up all the way in reverse.
```bash
~/Documents/deeplearning/cnet main *
❯ gcc main.c tensor.c train.c forward.c backward.c test.c spiral.c -o a -lm && ./a
pass 1). Cross Entropy loss: 1.098646	Model's Accuracy: 34.666668
pass 101). Cross Entropy loss: 0.665227	Model's Accuracy: 58.666668
pass 201). Cross Entropy loss: 0.668244	Model's Accuracy: 69.333336
pass 301). Cross Entropy loss: 0.526272	Model's Accuracy: 77.000000
pass 401). Cross Entropy loss: 0.286048	Model's Accuracy: 90.000000
pass 501). Cross Entropy loss: 0.227369	Model's Accuracy: 92.333336
pass 601). Cross Entropy loss: 0.184567	Model's Accuracy: 92.000000
pass 701). Cross Entropy loss: 0.211376	Model's Accuracy: 91.000000
pass 801). Cross Entropy loss: 0.137541	Model's Accuracy: 92.333336
pass 901). Cross Entropy loss: 0.127356	Model's Accuracy: 94.333336
pass 1001). Cross Entropy loss: 0.112057	Model's Accuracy: 95.333336
pass 1101). Cross Entropy loss: 0.100054	Model's Accuracy: 95.666664
pass 1201). Cross Entropy loss: 0.091026	Model's Accuracy: 96.666664
pass 1301). Cross Entropy loss: 0.082653	Model's Accuracy: 96.333336
pass 1401). Cross Entropy loss: 0.075853	Model's Accuracy: 98.000000
pass 1501). Cross Entropy loss: 0.068834	Model's Accuracy: 98.333336
pass 1601). Cross Entropy loss: 0.063110	Model's Accuracy: 98.666664
pass 1701). Cross Entropy loss: 0.058802	Model's Accuracy: 98.666664
pass 1801). Cross Entropy loss: 0.055171	Model's Accuracy: 98.666664
pass 1901). Cross Entropy loss: 0.052052	Model's Accuracy: 99.000000

Test Accuracy: 98.000000
```
Accuracy just doubled, now let's move to a real world dataset.

## 4. MNIST
implementation along with following the principles of - [CS-231n](https://cs231n.github.io/neural-networks-3/)

### 1. Sanity checks.
- check the inital loss before training on the whole dataset. checkout - [fbeb8bd](https://github.com/ayush00git/cnet/commit/fbeb8bd50bb78a5b658934a72d1e5f3911cb7c75)
- checking loss patterns with L2 regularization strength constant. checkout - [8596842](https://github.com/ayush00git/cnet/commit/859684225a5570734d1c373c4e3b5c1ae3ba22dc)
- overfit a tiy subset. on a tiny subset of MNIST let's say 20 images, the net should overfit it with loss decaying to 0 and training accurac reaching to 100%. checkout - [4f9b438](https://github.com/ayush00git/cnet/commit/4f9b438fba47798ef2c5d8fd04d1f0dbfefc2aef)

### 2. grad check done properly.
- verify gradients values. checkout - [ef9f8b7](https://github.com/ayush00git/cnet/commit/ef9f8b70ff7abcc60c7241659948e280becdaf50)
