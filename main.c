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
#include "test.h"
#include "visualize.h"

int main() {
    srand(time(NULL));

    Mat all = load_mnist_images("mnist_loader/data/MNIST/raw/train-images-idx3-ubyte");     // shape(60000, 784)
    int n = 1000;
    int *y_all = load_mnist_labels("mnist_loader/data/MNIST/raw/train-labels-idx1-ubyte", &n);

    Mat Xtest = load_mnist_images("mnist_loader/data/MNIST/raw/t10k-images-idx3-ubyte");     // shape(10000, 784)
    int *ytest = load_mnist_labels("mnist_loader/data/MNIST/raw/t10k-labels-idx1-ubyte", &n);

    int *y = y_all;

    // 2 layer-net.
    // initializing layer 1 parameters.
    Mat W1 = mat_alloc(784, 100);    // Shape(784x100)
    mat_rand(W1, 0.01);
    Mat b1 = mat_alloc(1, 100);
    real b1val[100] = {0};
    memcpy(b1.data, b1val, sizeof(b1val));

    Mat W2 = mat_alloc(100, 10); // Shape(10, 10)
    mat_rand(W2, 0.01);
    Mat b2 = mat_alloc(1, 10);
    real b2val[10] = {0};
    memcpy(b2.data, b2val, sizeof(b2val));

    Mat dW2 = mat_alloc(W2.rows, W2.cols);
    Mat db2 = mat_alloc(b2.rows, b2.cols);
    Mat dW1 = mat_alloc(W1.rows, W1.cols);
    Mat db1 = mat_alloc(b1.rows, b1.cols);

    real reg = 1e-4;
    real lr = 0.5;
    real mu = 0.9;

    // trying momentum_update instead of plain sgd_update.
    Mat vW1 = mat_alloc(W1.rows, W1.cols);
    Mat vb1 = mat_alloc(b1.rows, b1.cols);
    Mat vW2 = mat_alloc(W2.rows, W2.cols);
    Mat vb2 = mat_alloc(b2.rows, b2.cols);


    // all.rows is 60000 images, but 10k images are kept for
    // a validation pass.
    int idx[50000];
    for(int i = 0; i < 50000; i++) {
        idx[i] = i;
    }

    Mat Xtr = { 50000, 784, all.data };
    int *ytr = y_all;

    // allocating for batches.
    Mat Xb = mat_alloc(100, Xtr.cols);
    int yb[100];

    Mat Xval = { 10000, 784, all.data + 50000 * 784 };
    int *yval = y_all + 50000;

    Mat probstr = mat_alloc(Xtr.rows, W2.cols);
    Mat probsval = mat_alloc(Xval.rows, W2.cols);

    Mat preval = mat_alloc(Xval.rows, W1.cols);
    Mat hval = mat_alloc(preval.rows, preval.cols);
    // the whole training loop with L2 regularization ran on a
    // 50k set of training images. 500 batch, therefore a single batch would have 100 images.
    for(int epoch = 1; epoch <= 8; epoch++) {
        real loss;
        // the learning loop.
        shuffle(idx, 50000);
        for(int it = 0; it < 500; it++) {
            get_batch(Xb, yb, Xtr, ytr, idx, it * 100);
            loss = forward_backward(dW1, db1, dW2, db2, Xb, yb, W1, b1, W2, b2, reg);

            // update-to-weight ratio.
            // if((it % 499) == 0) {
            //     printf("Epoch %d\tU/W1: %e\n", epoch, (lr * mat_norm(dW1)) / mat_norm(W1));
            //     printf("Epoch %d\tU/W2: %e\n", epoch, (lr * mat_norm(dW2)) / mat_norm(W2));
            // }

            // try these updates with lr=0.5
            sgd_update(W1, dW1, lr);
            sgd_update(W2, dW2, lr);
            sgd_update(b1, db1, lr);
            sgd_update(b2, db2, lr);

            // try these updates with lr=0.05.
            // momentum_update(W1, dW1, vW1, lr, mu);      
            // momentum_update(b1, db1, vb1, lr, mu);      
            // momentum_update(W2, dW2, vW2, lr, mu);      
            // momentum_update(b2, db2, vb2, lr, mu);      
        }
        // learning loop finishes.

        // measuring for training set.
        // forward_probs(probstr, Xtr, W1, b1, W2, b2);
        // printf("Epoch %d.\tLoss: %f\tTraining Accuracy: %f\n", epoch, loss, evaluate_accuracy(probstr, ytr));
        // if((epoch % 2) == 0) lr *= 0.5;

        // computing for validation set.
        mat_mul(preval, Xval, W1);
        mat_add_row(preval, b1);
        relu(hval, preval);
        int dead = deactivated_neurons(hval, preval);
        // measuring for validation set.
        forward_probs(probsval, Xval, W1, b1, W2, b2);
        // no need of a backward pass and weights ain't being modified
        // hence we do not even need the l2 loss here. think validation set pass
        // as a testing set on a already trained net.
        real valloss = cross_entropy_loss(probsval, yval);

        // computing dead units produced due to relu, these don't update gradients.
        printf("Epoch %d.\tLoss: %f\tValidation Accuracy: %f\tDead units with lr %f: %d\n", epoch, valloss, evaluate_accuracy(probsval, yval), lr, dead);
    }

    Mat probstest = mat_alloc(10000, W2.cols);
    // testing the net's accuracy on the test set.
    forward_probs(probstest, Xtest, W1, b1, W2, b2);

    real testacc = evaluate_accuracy(probstest, ytest);
    printf("Testing on a test set: \n");
    printf("Testing Accuracy: %f", testacc);

    save_w1_filters(W1, "w1.pgm");

    mat_free(vW1);
    mat_free(vb1);
    mat_free(vW2);
    mat_free(vb2);
    mat_free(preval);
    mat_free(hval);
    mat_free(probstr);
    mat_free(probsval);
    mat_free(Xb);
    mat_free(W1);
    mat_free(b1);
    mat_free(W2);
    mat_free(b2);
    mat_free(all);
    mat_free(dW2);
    mat_free(dW1);
    mat_free(db1);
    mat_free(db2);
}
