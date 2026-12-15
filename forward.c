#include<math.h>
#include<assert.h>
#include "tensor.h"

// p_j = exp(s_j) / Σ_k exp(s_k)
void softmax(Mat out, Mat scores) {
    assert(out.rows == scores.rows && out.cols == scores.cols);
    for(int i = 0; i < scores.rows; i++) {
        float max = scores.data[i * scores.cols];   // not initalized to 0 because a row could all be -ve numbers as well.
        float sumofexp = 0;
        // find the maximum among a single row.
        for(int j = 0; j < scores.cols; j++) {
            float cls = scores.data[i * scores.cols + j];
            if(max < cls) {
                max = cls;
            }
        }
        // compute the running exponential sum of class score - max in that row.
        for(int j = 0; j < scores.cols; j++) {
            sumofexp += expf(scores.data[i * scores.cols + j] - max);
        }
        // divide each term by its sumofexp to get the softmax output.
        // the sum of rows in out would be = 1.
        for(int j = 0; j < scores.cols; j++) {
            float cls = scores.data[i * scores.cols + j];
            out.data[i * scores.cols + j] = expf(cls - max) / sumofexp;
        }
    }
}

// cross entropy. every input i (row) has a true label y[i].
// y would be a column vector of shape(1, scores.rows);
// Li = -log(p[i][y[i]]). p[i] is the probability of some feature j of a input i.
// take it from the output of softmax. note that y[i] is an index here.
// Total loss is the avg over Li for all N input (all rows).
float cross_entropy_loss(Mat prob, int *y) {
    float Lsum = 0.0;
    for(int i = 0; i < prob.rows; i++) {
        Lsum += -logf(prob.data[i * prob.cols + y[i]]);
    }
    return (Lsum / prob.rows);
}
