#include<assert.h>
#include<stdlib.h>
#include<string.h>

#include "tensor.h"
#include "forward.h"
#include "backward.h"
#include "l2_reg.h"

// sgd_update: does gradient descent updates for every parameter (weight or bias).
void sgd_update(Mat params, Mat grad, real lr) {
    assert(params.rows == grad.rows && params.cols == grad.cols);

    for(int i = 0; i < params.rows * params.cols; i++) {
        params.data[i] -= lr * grad.data[i];
    }
}

// evaluate_accuracy: tests the models training accuracy;
// later test_accuracy as well. remove the hardcoded values later.
real evaluate_accuracy(Mat probs, int *y) {
    // from each row the higher one's prob get compares to y.
    int correct = 0;

    for(int i = 0; i < probs.rows; i++) {
        int best = 0;
        for (int j = 1; j < probs.cols; j++)
            if (probs.data[i * probs.cols + j] > probs.data[i * probs.cols + best])
                best = j;
        if (best == y[i]) correct++;
    }
    return 100.0f * correct / probs.rows;
}

// forward_backward: takes a input through the forward and backward passes,
// also through the l2_grad but never through the update step, means the paramters
// are never updated.
float forward_backward(Mat dW1, Mat db1, Mat dW2, Mat db2, Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg) {
    // forward pass.
    Mat pre = mat_alloc(X.rows, W1.cols);
    Mat h = mat_alloc(pre.rows, pre.cols);
    Mat scores = mat_alloc(pre.rows, W2.cols);
    Mat probs = mat_alloc(scores.rows, scores.cols);

    mat_mul(pre, X, W1);
    mat_add_row(pre, b1);

    relu(h, pre);

    mat_mul(scores, h, W2);
    mat_add_row(scores, b2);

    softmax(probs, scores);

    // backward pass.
    Mat dscores = mat_alloc(scores.rows, scores.cols);
    Mat dh = mat_alloc(h.rows, h.cols);
    Mat dpre = mat_alloc(pre.rows, pre.cols);
    Mat dX = mat_alloc(X.rows, X.cols);

    softmax_loss_grad(dscores, probs, y);
    linear_backward(dW2, db2, dh, W2, dscores, h);
    backward_relu(dpre, dh, pre);
    linear_backward(dW1, db1, dX, W1, dpre, X);

    // L2
    l2_grad(dW1, W1, reg);
    l2_grad(dW2, W2, reg);

    // total loss.
    real loss = cross_entropy_loss(probs, y) + (0.5) * (reg) * (l2_loss(W1) + l2_loss(W2));

    mat_free(dscores);
    mat_free(pre);
    mat_free(h);
    mat_free(scores);
    mat_free(probs);
    mat_free(dh);
    mat_free(dpre);
    mat_free(dX);

    return loss;
}

// shuffle: Fisher-Yates algo: shuffles images in a mini-batch
// before sending the mini batch to a buffer.
void shuffle(int *idx, int n) {
    for(int i = (n - 1); i >= 1; i--) {
        int j = rand() % (i + 1);   // 0 to i;
        // swap(idx[i], idx[j]);
        int t = idx[i];
        idx[i] = idx[j];
        idx[j] = t;
    }
}

// get_batch: returns a mini-batch from the randomly shuffled set
// of training set.
void get_batch(Mat Xb, int *yb, Mat X, int *y, int *idx, int start) {
    for(int i = 0; i < Xb.rows; i++) {
        int src = idx[start + i];
        memcpy(&Xb.data[i * Xb.cols], &X.data[src * X.cols], X.cols * sizeof(real));
        yb[i] = y[src];
    }
}

// forward_probs: fills the probs for all number of rows. needed for computing
// the probs tensor over a mini-batch, or where the X set changes.
void forward_probs(Mat probs, Mat X, Mat W1, Mat b1, Mat W2, Mat b2) {
    // typical ahh forward pass.
    Mat pre = mat_alloc(X.rows, W1.cols);
    Mat h = mat_alloc(pre.rows, pre.cols);
    Mat scores = mat_alloc(h.rows, W2.cols);

    mat_mul(pre, X, W1);
    mat_add_row(pre, b1);

    relu(h, pre);

    mat_mul(scores, h, W2);
    mat_add_row(scores, b2);

    softmax(probs, scores);

    mat_free(scores);
    mat_free(h);
    mat_free(pre);
}

int deactivated_neurons(Mat h, Mat pre) {
    // h is a X.rows x W1.cols tensor (or pre.rows x pre.cols).
    assert(h.rows == pre.rows && h.cols == pre.cols);
    
    relu(h, pre);
    // every column of h that is completely set to 0 by the relu
    // is a dead neuron with no activations. hence no gradient for it.
    int dead = 0;
    for(int j = 0; j < h.cols; j++) {
        int alive = 0;
        for(int i = 0; i < h.rows; i++) {
            if(h.data[i * h.cols + j] > 0) {
                alive = 1;
                break;
            }
        }
        if(!alive) dead++;
    }
    return dead;
}

// momentum_update: Momentum keeps a velocity v for every weight,
// a running memory of past gradients.
// v = μ · v − lr · dW
// W = W + v
void momentum_update(Mat W, Mat dW, Mat v, real lr, real mu) {
    for(int i = 0; i < W.rows * W.cols; i++) {
        v.data[i] = (mu * v.data[i]) - (lr * dW.data[i]);
        W.data[i] += v.data[i];
    }
}
