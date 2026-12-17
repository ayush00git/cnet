#ifndef TEST_H
#define TEST_H

#include "tensor.h"

float test_weight_grad(Mat num_grad, Mat X, Mat W, Mat b, int *y, float h);
float test_pretrained_model(Mat W1, Mat b1, Mat W2, Mat b2);

#endif
