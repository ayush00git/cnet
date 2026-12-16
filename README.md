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
(Model is getting stucked at a accuracy of 53%) let;s move to ReLU and see.
```bash
~/Documents/deeplearning/cnet main *
❯ gcc main.c tensor.c forward.c backward.c train.c spiral.c -o a -lm && ./a
Weight tensor: 
0.004450	-0.004351	-0.006371	
0.003119	-0.007354	-0.003278	

pass 1). Cross Entropy loss: 1.218569	Model's Accuracy: 33.333332
cpass 101). Cross Entropy loss: 0.741795	Model's Accuracy: 51.666668
cpass 201). Cross Entropy loss: 0.736938	Model's Accuracy: 52.333332
cpass 301). Cross Entropy loss: 0.736538	Model's Accuracy: 52.333332
cpass 401). Cross Entropy loss: 0.736496	Model's Accuracy: 52.333332
cpass 501). Cross Entropy loss: 0.736491	Model's Accuracy: 52.333332
cpass 601). Cross Entropy loss: 0.736491	Model's Accuracy: 52.666668
cpass 701). Cross Entropy loss: 0.736491	Model's Accuracy: 52.666668
cpass 801). Cross Entropy loss: 0.736491	Model's Accuracy: 52.666668
cpass 901). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1001). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1101). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1201). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1301). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1401). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1501). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1601). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1701). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1801). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668
cpass 1901). Cross Entropy loss: 0.736490	Model's Accuracy: 52.666668

```
