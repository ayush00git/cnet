#include "tensor.h"

// total loss when regularization is added to the net.
// total loss = data loss + 0.5 + reg + (W1^2 + W2^2). data loss is the cross entropy loss.
float l2_loss(Mat W) {
    float l2loss = 0.0;
    for(int i = 0; i < W.rows * W.cols; i++) {
        l2loss += (W.data[i] * W.data[i]);
    }
    return l2loss;
}

// l2 regularization term = (1/2) * reg * w^2.
// gradient = reg * w.
void l2_grad(Mat dW, Mat W, float reg) {
    for(int i = 0; i < W.rows * W.cols; i++) {
        dW.data[i] += reg * W.data[i];
    }
}
