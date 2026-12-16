#include<assert.h>

#include "tensor.h"

// sgd_update: does gradient descent updates for every parameter (weight or bias).
void sgd_update(Mat params, Mat grad, float lr) {
    assert(params.rows == grad.rows && params.cols == grad.cols);

    for(int i = 0; i < params.rows * params.cols; i++) {
        params.data[i] -= lr * grad.data[i];
    }
}
