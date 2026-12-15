#ifndef BACKWARD_H
#define BACKWARD_H
#include "tensor.h"

void softmax_loss_grad(Mat dscores, Mat prob, int *y);

#endif
