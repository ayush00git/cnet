#ifndef L2_REG_H
#define L2_REG_H

#include "tensor.h"

float l2_loss(Mat W);
void l2_grad(Mat dW, Mat W, float reg);

#endif
