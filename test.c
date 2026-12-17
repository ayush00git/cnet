#include<assert.h>

#include "tensor.h"
#include "forward.h"
#include "train.h"
#include "spiral.h"

// test_weight_grad: nudge a random W[x][y] and compute L+ and L-
// it's dW[x][y] says that nudging W[x][y] changes loss by a amount
// *dW[x][y].
void test_weight_grad(Mat num_grad, Mat X, Mat W, Mat b, int *y, float h) {
    assert(num_grad.rows == W.rows && num_grad.cols == W.cols);

    for(int i = 0; i < W.rows * W.cols; i++) {
        float test_weight = W.data[i];  // can pick any random.
        float inc_nudged_weight = test_weight + h;   // h is a very tiny amount.
        float dec_nudged_weight = test_weight - h;

        float original_value = W.data[i];

        // compute L+ L-.
        // the term (numerical gradient) -> (L+ - L-) / (2h) should match dW[].
        W.data[i] = inc_nudged_weight;
        float Lp = forward_loss(X, W, b, y);
        
        W.data[i] = dec_nudged_weight;
        float Lm = forward_loss(X, W, b, y);

        float numerical_grad = (Lp - Lm) / (2 * h);
        W.data[i] = original_value;

        num_grad.data[i] = numerical_grad;
    }
}

// test_pretrained_model: measures accuracy on a fresh spiral the net never saw.
// Forward pass only: no backward, no update. W1, b1, W2, b2 are the trained params.
// A new call to generate_spiral_dataset gives new random noise, so these are new points
// from the same spirals. Test acc close to train acc means it learned the shape;
// much lower means it memorized the training points (overfitting).
float test_pretrained_model(Mat W1, Mat b1, Mat W2, Mat b2) {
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

    float acc = evaluate_accuracy(probs, y_test);

    mat_free(X_test);
    mat_free(pre);
    mat_free(h);
    mat_free(scores);
    mat_free(probs);

    return acc;
}