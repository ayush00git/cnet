#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "mnist.h"
#include "forward.h"
#include "backward.h"
#include "l2_reg.h"
#include "train.h"

int main() {
    srand(time(NULL));

    Mat all = load_mnist_images("mnist_loader/data/MNIST/raw/train-images-idx3-ubyte");     // shape(60000, 784)
    int n = 1000;
    int *y_all = load_mnist_labels("mnist_loader/data/MNIST/raw/train-labels-idx1-ubyte", &n);

    Mat X = { 20, 784, all.data };    // tensor X is of shape(20x784).
    int *y = y_all;     // 20 true labels.

    // 2 layer-net.
    // initializing layer 1 parameters.
    Mat W1 = mat_alloc(784, 10);    // Shape(784x10)
    mat_rand(W1, 0.01);
    Mat b1 = mat_alloc(1, 10);
    float b1val[10] = {0};
    memcpy(b1.data, b1val, sizeof(b1val));

    Mat pre = mat_alloc(X.rows, W1.cols);   // Shape(20, 10)
    Mat h = mat_alloc(pre.rows, pre.cols);  // Shape(20, 10)

    Mat W2 = mat_alloc(10, 10); // Shape(10, 10)
    mat_rand(W2, 0.01);
    Mat b2 = mat_alloc(1, 10);

    Mat scores = mat_alloc(h.rows, W2.cols);
    Mat probs = mat_alloc(scores.rows, scores.cols);


    Mat dscores = mat_alloc(scores.rows, scores.cols);
    Mat dpre = mat_alloc(pre.rows, pre.cols);
    Mat dh = mat_alloc(h.rows, h.cols);
    Mat dW2 = mat_alloc(W2.rows, W2.cols);
    Mat db2 = mat_alloc(b2.rows, b2.cols);
    Mat dW1 = mat_alloc(W1.rows, W1.cols);
    Mat db1 = mat_alloc(b1.rows, b1.cols);
    Mat dX = mat_alloc(X.rows, X.cols);

    int reg = 0;
    float lr = 0.5;

    // the whole training loop with L2 regularization ran on a
    // small set of training images.
    for(int i = 1; i <= 500; i++) {
        // forward pass.
        mat_mul(pre, X, W1);
        mat_add_row(pre, b1);

        relu(h, pre);
        
        mat_mul(scores, h, W2);
        mat_add_row(scores, b2);

        softmax(probs, scores);

        // backward pass.
        softmax_loss_grad(dscores, probs, y);
        linear_backward(dW2, db2, dh, W2, dscores, h);
        backward_relu(dpre, dh, pre);
        linear_backward(dW1, db1, dX, W1, dpre, X);

        l2_grad(dW2, W2, reg);
        l2_grad(dW1, W1, reg);

        // gradient update.
        sgd_update(W2, dW2, lr);
        sgd_update(b2, db2, lr);
        sgd_update(W1, dW1, lr);
        sgd_update(b1, db1, lr);

        if((i % 50) == 0) {
            float loss = cross_entropy_loss(probs, y) + (0.5) * reg * (l2_loss(W1) + l2_loss(W2));
            printf("pass %d). Total loss: %f\tTrain Accuracy: %f\n", i, loss, evaluate_accuracy(probs, y));
        }
    }


    mat_free(pre);
    mat_free(W1);
    mat_free(b1);
    mat_free(W2);
    mat_free(b2);
    mat_free(scores);
    mat_free(probs);
    mat_free(all);
    mat_free(dW2);
    mat_free(dW1);
    mat_free(db1);
    mat_free(db2);
    mat_free(dscores);
    mat_free(dpre);
    mat_free(dh);
    mat_free(dX);
}
