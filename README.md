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

pass 1). Cross Entropy loss: 1.218569	    Model's Accuracy: 33.333332
pass 101). Cross Entropy loss: 0.741795	    Model's Accuracy: 51.666668
pass 201). Cross Entropy loss: 0.736938	    Model's Accuracy: 52.333332
pass 301). Cross Entropy loss: 0.736538	    Model's Accuracy: 52.333332
pass 401). Cross Entropy loss: 0.736496	    Model's Accuracy: 52.333332
pass 501). Cross Entropy loss: 0.736491	    Model's Accuracy: 52.333332
pass 601). Cross Entropy loss: 0.736491	    Model's Accuracy: 52.666668
pass 701). Cross Entropy loss: 0.736491	    Model's Accuracy: 52.666668
pass 801). Cross Entropy loss: 0.736491	    Model's Accuracy: 52.666668
pass 901). Cross Entropy loss: 0.736490	    Model's Accuracy: 52.666668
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
pass 1). Cross Entropy loss: 1.098646	    Model's Accuracy: 34.666668
pass 101). Cross Entropy loss: 0.665227	    Model's Accuracy: 58.666668
pass 201). Cross Entropy loss: 0.668244	    Model's Accuracy: 69.333336
pass 301). Cross Entropy loss: 0.526272	    Model's Accuracy: 77.000000
pass 401). Cross Entropy loss: 0.286048	    Model's Accuracy: 90.000000
pass 501). Cross Entropy loss: 0.227369	    Model's Accuracy: 92.333336
pass 601). Cross Entropy loss: 0.184567	    Model's Accuracy: 92.000000
pass 701). Cross Entropy loss: 0.211376	    Model's Accuracy: 91.000000
pass 801). Cross Entropy loss: 0.137541	    Model's Accuracy: 92.333336
pass 901). Cross Entropy loss: 0.127356	    Model's Accuracy: 94.333336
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
with reg = 0
```bash
~/Documents/deeplearning/cnet main *+
❯ ./a
W1[3107]  ana=9.575734e-06  num=9.575740e-06  rel=6.862625e-07
W1[3867]  ana=-5.028956e-03  num=-5.028956e-03  rel=1.453029e-09
W1[3924]  ana=-6.360188e-06  num=-6.360179e-06  rel=1.438269e-06
W1[2944]  ana=1.247686e-03  num=1.247686e-03  rel=9.175793e-09
W1[809]  ana=8.394724e-06  num=8.394729e-06  rel=6.337703e-07
b1[2]  ana=-5.946212e-02  num=-5.946212e-02  rel=3.700915e-11
b1[0]  ana=-2.286747e-02  num=-2.286747e-02  rel=2.478050e-10
b1[7]  ana=-4.155511e-02  num=-4.155511e-02  rel=3.872462e-11
b1[7]  ana=-4.155511e-02  num=-4.155511e-02  rel=3.872462e-11
b1[9]  ana=0.000000e+00  num=0.000000e+00  rel=0.000000e+00
W2[38]  ana=2.180200e-06  num=2.180189e-06  rel=4.653209e-06
W2[85]  ana=-3.349351e-06  num=-3.349343e-06  rel=2.521216e-06
W2[79]  ana=-1.516070e-03  num=-1.516070e-03  rel=5.566794e-09
W2[76]  ana=-1.525193e-03  num=-1.525193e-03  rel=5.290066e-09
W2[89]  ana=5.271399e-06  num=5.271406e-06  rel=1.220621e-06
b2[6]  ana=2.169419e-02  num=2.169419e-02  rel=4.712100e-10
b2[4]  ana=-1.285391e-01  num=-1.285391e-01  rel=1.430176e-11
b2[4]  ana=-1.285391e-01  num=-1.285391e-01  rel=1.430176e-11
b2[0]  ana=1.192401e-01  num=1.192401e-01  rel=1.359150e-10
b2[0]  ana=1.192401e-01  num=1.192401e-01  rel=1.359150e-10
```
with reg = 1
```bash

~/Documents/deeplearning/cnet main *+
❯ git add *.c *.h && ./a
W1[6345]  ana=-1.221865e-02  num=-1.221865e-02  rel=9.502855e-10
W1[3048]  ana=9.314693e-06  num=9.314682e-06  rel=1.105028e-06
W1[2518]  ana=3.298053e-06  num=3.298051e-06  rel=7.968294e-07
W1[1991]  ana=3.129269e-06  num=3.129275e-06  rel=1.802415e-06
W1[6444]  ana=3.102037e-06  num=3.102041e-06  rel=1.153384e-06
b1[6]  ana=0.000000e+00  num=0.000000e+00  rel=0.000000e+00
b1[2]  ana=0.000000e+00  num=0.000000e+00  rel=0.000000e+00
b1[1]  ana=0.000000e+00  num=0.000000e+00  rel=0.000000e+00
b1[2]  ana=0.000000e+00  num=0.000000e+00  rel=0.000000e+00
b1[1]  ana=0.000000e+00  num=0.000000e+00  rel=0.000000e+00
W2[9]  ana=-5.924267e-03  num=-5.924267e-03  rel=5.815113e-10
W2[81]  ana=-5.775213e-03  num=-5.775213e-03  rel=2.307300e-09
W2[31]  ana=-2.046741e-02  num=-2.046741e-02  rel=1.942710e-10
W2[2]  ana=-5.910865e-03  num=-5.910865e-03  rel=1.104763e-09
W2[82]  ana=-5.767401e-03  num=-5.767401e-03  rel=1.322354e-09
b2[2]  ana=5.066839e-02  num=5.066839e-02  rel=2.034635e-10
b2[2]  ana=5.066839e-02  num=5.066839e-02  rel=2.034635e-10
b2[8]  ana=5.066613e-02  num=5.066613e-02  rel=1.886334e-10
b2[1]  ana=5.067741e-02  num=5.067741e-02  rel=1.416267e-10
b2[8]  ana=5.066613e-02  num=5.066613e-02  rel=1.886334e-10
```
well below the recommended range of 1e-4.

### 3. Babysitting the Learning process.
- instead of gradient updates per image, we do it over a mini-batch of training set, validation set exluding. checkout - [e538429](https://github.com/ayush00git/cnet/commit/e5384290fc72a2b520d3401eb820e065621028b5)
```bash
cnet on  main [!] via C v21.0.0-clang
❯ gcc *.c -o a -lm && ./a
Epoch 1.        Loss: 2.302607
Epoch 1.        Loss: 1.984884
Epoch 1.        Loss: 0.689893
Epoch 1.        Loss: 0.579863
Epoch 1.        Loss: 0.489689
Epoch 2.        Loss: 0.384072
Epoch 2.        Loss: 0.352828
Epoch 2.        Loss: 0.391180
Epoch 2.        Loss: 0.495125
Epoch 2.        Loss: 0.238729
Epoch 3.        Loss: 0.263587
Epoch 3.        Loss: 0.344589
Epoch 3.        Loss: 0.323470
Epoch 3.        Loss: 0.290957
Epoch 3.        Loss: 0.510977
Epoch 4.        Loss: 0.285562
Epoch 4.        Loss: 0.292724
Epoch 4.        Loss: 0.227405
Epoch 4.        Loss: 0.300092
Epoch 4.        Loss: 0.230771
```
loss drops gradually from epoch 1 to epoch 2, but settles around 0.3 to 0.2 around last epoches.

- train vs validation accuracy after each epoch. gap bw goth tells us two things,
- - 1. if gap is higher, ofc with the train acc being much, then the net is overfitting, so fix is more data or increasing regularization.
- - 2. if gap is smaller, but both are lower - the net is smaller and we need to make it bigg.
checkout - [bff6cfb](https://github.com/ayush00git/cnet/commit/bff6cfb2235480d1a4c163bad705a309345e11f1)

- update-to-weight ratio. better if it is 1e-3, it means each step changes the weight by 0.1%. it too low like 1e-5 indicates the lr is too low. checkout - [9b19e09](https://github.com/ayush00git/cnet/commit/9b19e09213d06bd1e83f1bea55ebdc63b65524fb).
- dead relu. relu deactivates -ve weight, so those neurons doesn;t accounts in gradient updates, wasting capacity. because high lr turns the weights to much -ve magnitude (vanilla update) checkout - [d585595](https://github.com/ayush00git/cnet/commit/d5855956bfb1bfc811ae0cefea88d9055bad61f7)
```bash
cnet on  main [!] via C v21.0.0-clang
❯ gcc -O2 *.c -o a -lm && ./a
Epoch 1.        Loss: 0.174184  Validation Accuracy: 94.980003  Dead units with lr 0.500000: 0
Epoch 2.        Loss: 0.124250  Validation Accuracy: 96.230003  Dead units with lr 0.500000: 0
Epoch 3.        Loss: 0.101095  Validation Accuracy: 96.970001  Dead units with lr 0.500000: 0
Epoch 4.        Loss: 0.087752  Validation Accuracy: 97.360001  Dead units with lr 0.500000: 0

cnet on  main [!] via C v21.0.0-clang took 28s
❯ gcc -O2 *.c -o a -lm && ./a
Epoch 1.        Loss: 2.311007  Validation Accuracy: 9.900000   Dead units with lr 5.000000: 96
Epoch 2.        Loss: 2.314232  Validation Accuracy: 10.900000  Dead units with lr 5.000000: 98
Epoch 3.        Loss: 2.312255  Validation Accuracy: 9.610000   Dead units with lr 5.000000: 98
Epoch 4.        Loss: 2.310580  Validation Accuracy: 10.640000  Dead units with lr 5.000000: 98
```

### 4. Momentum Update.
momentum_update gives better results as compared to a plain sgd update as a less learning rate.

sgd_update at lr=0.5
```bash
cnet on  main [!] via C v21.0.0-clang took 29s
❯ gcc -O2 *.c -o a -lm && ./a
Epoch 1.        Loss: 0.208132  Validation Accuracy: 93.610001  Dead units with lr 0.500000: 2
Epoch 2.        Loss: 0.125950  Validation Accuracy: 96.160004  Dead units with lr 0.500000: 2
Epoch 3.        Loss: 0.111175  Validation Accuracy: 96.559998  Dead units with lr 0.500000: 2
Epoch 4.        Loss: 0.088015  Validation Accuracy: 97.330002  Dead units with lr 0.500000: 2
```
momentum_update at lr=0.05
```bash
cnet on  main [!] via C v21.0.0-clang
❯ gcc -O2 *.c -o a -lm && ./a
Epoch 1.        Loss: 0.180043  Validation Accuracy: 94.940002  Dead units with lr 0.050000: 0
Epoch 2.        Loss: 0.129931  Validation Accuracy: 96.389999  Dead units with lr 0.050000: 0
Epoch 3.        Loss: 0.109802  Validation Accuracy: 96.790001  Dead units with lr 0.050000: 0
Epoch 4.        Loss: 0.099873  Validation Accuracy: 96.949997  Dead units with lr 0.050000: 0
```

### 5. Learning rate decay.
Starting with a high learning rate at start may benefit because the parameters are far away from good. but as the learning process continues, a high learning rate just takes jumps around the good, never reaching the actual good. so every particular stance of epoch try decaying the learning rate, so the net starts with a high learning rate and a lower at the end.
- constant lr = 0.5 on a sgd_update.
```bash
cnet on  main [!] via C v21.0.0-clang took 28s
❯ gcc -O2 *.c -o a -lm && ./a
Epoch 1.        Loss: 0.163422  Validation Accuracy: 95.309998  Dead units with lr 0.500000: 0
Epoch 2.        Loss: 0.138120  Validation Accuracy: 96.050003  Dead units with lr 0.500000: 0
Epoch 3.        Loss: 0.097814  Validation Accuracy: 97.260002  Dead units with lr 0.500000: 0
Epoch 4.        Loss: 0.085290  Validation Accuracy: 97.470001  Dead units with lr 0.500000: 0
Epoch 5.        Loss: 0.088814  Validation Accuracy: 97.449997  Dead units with lr 0.500000: 0
Epoch 6.        Loss: 0.080098  Validation Accuracy: 97.760002  Dead units with lr 0.500000: 0
Epoch 7.        Loss: 0.082572  Validation Accuracy: 97.400002  Dead units with lr 0.500000: 0
Epoch 8.        Loss: 0.075387  Validation Accuracy: 97.739998  Dead units with lr 0.500000: 0
```
- lr = 0.5 with decaying half over every 2nd epoch.
```sh
cnet on  main [!] via C v21.0.0-clang took 27s
❯ gcc -O2 *.c -o a -lm && ./a
Epoch 1.        Loss: 0.166630  Validation Accuracy: 95.230003  Dead units with lr 0.500000: 0
Epoch 2.        Loss: 0.146311  Validation Accuracy: 95.459999  Dead units with lr 0.250000: 0
Epoch 3.        Loss: 0.107184  Validation Accuracy: 96.970001  Dead units with lr 0.250000: 0
Epoch 4.        Loss: 0.096453  Validation Accuracy: 97.150002  Dead units with lr 0.125000: 0
Epoch 5.        Loss: 0.090895  Validation Accuracy: 97.440002  Dead units with lr 0.125000: 0
Epoch 6.        Loss: 0.087225  Validation Accuracy: 97.550003  Dead units with lr 0.062500: 0
Epoch 7.        Loss: 0.085821  Validation Accuracy: 97.599998  Dead units with lr 0.062500: 0
Epoch 8.        Loss: 0.085893  Validation Accuracy: 97.580002  Dead units with lr 0.031250: 0
```
lmao almost same. and constant lr one has a better accuracy, can;t say that but, it may be noise.

### 6. Visualizing the first layer. W1
![alt text](w1.png)
this is what the net sees.
