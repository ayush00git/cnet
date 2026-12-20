#ifndef TRAIN_H
#define TRAIN_H

#include "tensor.h"

void sgd_update(Mat param, Mat grad, real lr);
real evaluate_accuracy(Mat probs, int *y);
float forward_backward(Mat dW1, Mat db1, Mat dW2, Mat db2, Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg);
void shuffle(int *idx, int n);
void get_batch(Mat Xb, int *yb, Mat X, int *y, int *idx, int start);
void forward_probs(Mat probs, Mat X, Mat W1, Mat b1, Mat W2, Mat b2);
int deactivated_neurons(Mat h, Mat pre);
void momentum_update(Mat W, Mat dW, Mat v, real lr, real mu);

#endif
