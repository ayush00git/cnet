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
