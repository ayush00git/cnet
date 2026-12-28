#include<stdio.h>
#include<assert.h>
#include<stdlib.h>
#include<math.h>

#include "tensor.h"
#include "forward.h"
#include "train.h"
#include "spiral.h"
#include "l2_reg.h"

// test_weight_grad: nudge a random W[x][y] and compute L+ and L-
// it's dW[x][y] says that nudging W[x][y] changes loss by a amount
// *dW[x][y].
void test_weight_grad(Mat num_grad, Mat X, Mat W, Mat b, int *y, real h) {
    assert(num_grad.rows == W.rows && num_grad.cols == W.cols);

    for(int i = 0; i < W.rows * W.cols; i++) {
        real test_weight = W.data[i];  // can pick any random.
        real inc_nudged_weight = test_weight + h;   // h is a very tiny amount.
        real dec_nudged_weight = test_weight - h;

        real original_value = W.data[i];

        // compute L+ L-.
        // the term (numerical gradient) -> (L+ - L-) / (2h) should match dW[].
        W.data[i] = inc_nudged_weight;
        real Lp = forward_loss(X, W, b, y);
        
        W.data[i] = dec_nudged_weight;
        real Lm = forward_loss(X, W, b, y);

        real numerical_grad = (Lp - Lm) / (2 * h);
        W.data[i] = original_value;

        num_grad.data[i] = numerical_grad;
    }
}

// test_pretrained_model: measures accuracy on a fresh spiral the net never saw.
// Forward pass only: no backward, no update. W1, b1, W2, b2 are the trained params.
// A new call to generate_spiral_dataset gives new random noise, so these are new points
// from the same spirals. Test acc close to train acc means it learned the shape;
// much lower means it memorized the training points (overfitting).
real test_pretrained_model(Mat W1, Mat b1, Mat W2, Mat b2) {
    int N = 300;
    Mat X_test = mat_alloc(N, W1.rows);     // N x D
    int y_test[300];
    generate_spiral_dataset(X_test, y_test);

    Mat pre = mat_alloc(N, W1.cols);     // N x H
    Mat h = mat_alloc(N, W1.cols);     // N x H
    Mat scores = mat_alloc(N, W2.cols);     // N x C
    Mat probs = mat_alloc(N, W2.cols);     // N x C

    // forward pass.
    mat_mul(pre, X_test, W1);
    mat_add_row(pre, b1);
    relu(h, pre);
    mat_mul(scores, h, W2);
    mat_add_row(scores, b2);
    softmax(probs, scores);

    real acc = evaluate_accuracy(probs, y_test);

    mat_free(X_test);
    mat_free(pre);
    mat_free(h);
    mat_free(scores);
    mat_free(probs);

    return acc;
}

// test_forward_loss_2layer: A loss-only forward pass.
// total loss in a forward pass of a 2 layer net, 
// total_loss = cross_entropy_loss + (0.5) * reg * (l2_loss(W1) + l2_loss(W2));
real test_forward_loss_2layer(Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg) {
    Mat pre = mat_alloc(X.rows, W1.cols);
    Mat h = mat_alloc(pre.rows, pre.cols);
    Mat scores = mat_alloc(h.rows, W2.cols);
    Mat probs = mat_alloc(scores.rows, scores.cols);

    // forward pass.
    mat_mul(pre, X, W1);
    mat_add_row(pre, b1);

    relu(h, pre);

    mat_mul(scores, h, W2);
    mat_add_row(scores, b2);

    softmax(probs, scores);
    real data_loss = cross_entropy_loss(probs, y);

    real loss = data_loss + (0.5) * reg * (l2_loss(W1) + l2_loss(W2));

    mat_free(h);
    mat_free(pre);
    mat_free(scores);
    mat_free(probs);

    return loss;
}

void test_grad_check(Mat param, Mat dparam, const char* name, Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg) {
    // check some random index for gradient checks and compute
    // relative error = (|analytical grad| - |numerical grad|) / max (|analytical|, |numerical|).
    // must be 0 to pass. or very very close to 0.
    int n = param.rows * param.cols;
    real h = 1e-5;

    // we only check for 5 random, checking gradients for all
    // index would be costly especially when dataset it too huge,
    // or something on a ConvNet like net.
    for(int i = 0; i < 5; i++) {
        int k = rand() % n;         // 0 to (n - 1).

        // analytical gradient.
        real anl = dparam.data[k];

        real org = param.data[k];

        // Lp
        param.data[k] += h;
        real Lp = test_forward_loss_2layer(X, y, W1, b1, W2, b2, reg);

        // Lm
        param.data[k] = org;
        param.data[k] -= h;
        real Lm = test_forward_loss_2layer(X, y, W1, b1, W2, b2, reg);

        // numerical gradient.
        real num = (Lp - Lm) / (2 * h);

        param.data[k] = org;

        real denom = fmax(fabs(anl), fabs(num));
        real relative_error = (denom == 0) ? 0 : fabs(anl - num) / denom;   // 0 means test pass.
        printf("%s[%d]  ana=%e  num=%e  rel=%e\n", name, k, anl, num, relative_error);
    }
}
