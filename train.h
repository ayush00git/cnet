#ifndef TRAIN_H
#define TRAIN_H

#include "tensor.h"

void sgd_update(Mat param, Mat grad, real lr);
real evaluate_accuracy(Mat probs, int *y);

#endif
