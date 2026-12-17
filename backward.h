#ifndef BACKWARD_H
#define BACKWARD_H
#include "tensor.h"

void softmax_loss_grad(Mat dscores, Mat prob, int *y);
void linear_backward(Mat dW, Mat db, Mat din, Mat W, Mat dout, Mat in);
void backward_relu(Mat din, Mat dout, Mat in);

#endif
