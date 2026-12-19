#ifndef TRAIN_H
#define TRAIN_H

#include "tensor.h"

void sgd_update(Mat param, Mat grad, real lr);
real evaluate_accuracy(Mat probs, int *y);
void forward_backward(Mat dW1, Mat db1, Mat dW2, Mat db2, Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg);

#endif
