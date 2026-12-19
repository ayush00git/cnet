#ifndef TEST_H
#define TEST_H

#include "tensor.h"

real test_weight_grad(Mat num_grad, Mat X, Mat W, Mat b, int *y, real h);
real test_pretrained_model(Mat W1, Mat b1, Mat W2, Mat b2);
real test_forward_loss_2layer(Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg);
void test_grad_check(Mat param, Mat dparam, const char* name, Mat X, int *y, Mat W1, Mat b1, Mat W2, Mat b2, real reg);

#endif
