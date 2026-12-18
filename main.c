#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "mnist.h"
#include "forward.h"
#include "l2_reg.h"

int main() {
    srand(time(NULL));

    Mat all = load_mnist_images("mnist_loader/data/MNIST/raw/train-images-idx3-ubyte");     // shape(60000, 784)
    int n = 1000;
    int *y_all = load_mnist_labels("mnist_loader/data/MNIST/raw/train-labels-idx1-ubyte", &n);

    Mat X = { 1000, 784, all.data };    // tensor X is of shape(1000x784).
    int *y = y_all;     // 1000 true labels.

    // 2 layer-net.
    // initializing layer 1 parameters.
    Mat W1 = mat_alloc(784, 10);    // Shape(784x10)
    mat_rand(W1, 0.01);
    Mat b1 = mat_alloc(1, 10);
    float b1val[10] = {0};
    memcpy(b1.data, b1val, sizeof(b1val));

    Mat pre = mat_alloc(X.rows, W1.cols);
    mat_mul(pre, X, W1);
    mat_add_row(pre, b1);

    Mat h = mat_alloc(pre.rows, pre.cols);  // Shape(1000, 10)
    relu(h, pre);
    
    Mat W2 = mat_alloc(10, 10); // Shape(10, 10)
    mat_rand(W2, 0.01);
    Mat b2 = mat_alloc(1, 10);
    memcpy(b2.data, b1val, sizeof(b1val));

    Mat scores = mat_alloc(h.rows, W2.cols);
    mat_mul(scores, h, W2);
    mat_add_row(scores, b2);

    Mat probs = mat_alloc(scores.rows, scores.cols);
    softmax(probs, scores);

    // 10 output classes, so a uniform prob of 0.1 would be given to each class
    // by softmax classifer, hence loss = -ln(0.1) = 2.302.
    float data_loss = cross_entropy_loss(probs, y);
    printf("Cross Entropy loss: %f\n", data_loss);

    int reg = 0;
    printf("Regularizaton strength: %d", reg);
    float total_loss = data_loss + (0.5) * reg * (l2_loss(W1) + l2_loss(W2));
    printf("\nTotal loss: %f", total_loss);

    mat_free(pre);
    mat_free(W1);
    mat_free(b1);
    mat_free(W2);
    mat_free(b2);
    mat_free(scores);
    mat_free(probs);
    mat_free(all);
}
