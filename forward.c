#include<math.h>
#include<assert.h>
#include "tensor.h"

// p_j = exp(s_j) / Σ_k exp(s_k)
void softmax(Mat out, Mat scores) {
    assert(out.rows == scores.rows && out.cols == scores.cols);
    for(int i = 0; i < scores.rows; i++) {
        real max = scores.data[i * scores.cols];   // not initalized to 0 because a row could all be -ve numbers as well.
        real sumofexp = 0;
        // find the maximum among a single row.
        for(int j = 0; j < scores.cols; j++) {
            real cls = scores.data[i * scores.cols + j];
            if(max < cls) {
                max = cls;
            }
        }
        // compute the running exponential sum of class score - max in that row.
        for(int j = 0; j < scores.cols; j++) {
            sumofexp += exp(scores.data[i * scores.cols + j] - max);
        }
        // divide each term by its sumofexp to get the softmax output.
        // the sum of rows in out would be = 1.
        for(int j = 0; j < scores.cols; j++) {
            real cls = scores.data[i * scores.cols + j];
            out.data[i * scores.cols + j] = exp(cls - max) / sumofexp;
        }
    }
}

// cross entropy. every input i (row) has a true label y[i].
// y would be a column vector of shape(1, scores.rows);
// Li = -log(p[i][y[i]]). p[i] is the probability of some feature j of a input i.
// take it from the output of softmax. note that y[i] is an index here.
// Total loss is the avg over Li for all N input (all rows).
real cross_entropy_loss(Mat prob, int *y) {
    real Lsum = 0.0;
    for(int i = 0; i < prob.rows; i++) {
        Lsum += -log(prob.data[i * prob.cols + y[i]]);
    }
    return (Lsum / prob.rows);
}

// forward_loss: computes the cross entropy loss in a forward pass in one go.
real forward_loss(Mat X, Mat W, Mat b, int *y) {
    assert(X.cols == W.rows);
    assert(b.rows == 1);

    Mat scores = mat_alloc(X.rows, W.cols);
    // forward pass.
    // 1. computing the scores tensor.
    mat_mul(scores, X, W);
    mat_add_row(scores, b);

    // 2. softmax.
    Mat probs = mat_alloc(scores.rows, scores.cols);
    softmax(probs, scores);
    
    // 3. cross entropy loss.
    real loss = cross_entropy_loss(probs, y);

    mat_free(scores);
    mat_free(probs);

    return loss;
}

// relu(Rectified Linear Unit): an activation function that eliminates
// -ve parameters and introduces non-linearity.
void relu(Mat out, Mat in) {
    assert(out.rows == in.rows && out.cols == in.cols);
    for(int i = 0; i < in.rows * in.cols; i++) {
        out.data[i] = (in.data[i] > 0) ? in.data[i] : 0;
    }
}
