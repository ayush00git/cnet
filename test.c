#include<assert.h>

#include "tensor.h"
#include "forward.h"

// test_weight_grad: nudge a random W[x][y] and compute L+ and L-
// it's dW[x][y] says that nudging W[x][y] changes loss by a amount
// *dW[x][y].
void test_weight_grad(Mat num_grad, Mat X, Mat W, Mat b, int *y, float h) {

    assert(num_grad.rows == W.rows && num_grad.cols == W.cols);

    for(int i = 0; i < W.rows * W.cols; i++) {
        float test_weight = W.data[2];  // can pick any random.
        float inc_nudged_weight = test_weight + h;   // h is a very tiny amount.
        float dec_nudged_weight = test_weight - h;

        float original_value = W.data[2];

        // compute L+ L-.
        // the term (L+ - L-) / (2h) should match dW[].
        W.data[2] = inc_nudged_weight;
        float Lp = forward_loss(X, W, b, y);
        
        W.data[2] = dec_nudged_weight;
        float Lm = forward_loss(X, W, b, y);

        float numerical_grad = (Lp - Lm) / (2 * h);
        W.data[2] = original_value;
    }
}