#include<assert.h>

#include "tensor.h"

// sgd_update: does gradient descent updates for every parameter (weight or bias).
void sgd_update(Mat params, Mat grad, float lr) {
    assert(params.rows == grad.rows && params.cols == grad.cols);

    for(int i = 0; i < params.rows * params.cols; i++) {
        params.data[i] -= lr * grad.data[i];
    }
}

// evaluate_accuracy: tests the models training accuracy;
// later test_accuracy as well. remove the hardcoded values later.
float evaluate_accuracy(Mat probs, int *y) {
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
