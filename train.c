#include<assert.h>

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
void forward_backward(Mat dW1, Mat db1, Mat dW2, Mat db2, Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg) {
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

    mat_free(dscores);
    mat_free(pre);
    mat_free(h);
    mat_free(scores);
    mat_free(probs);
    mat_free(dh);
    mat_free(dpre);
    mat_free(dX);
}
