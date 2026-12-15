#ifndef FORWARD_H
#define FORWARD_H
#include "tensor.h"

void softmax(Mat out, Mat scores);
float cross_entropy_loss(Mat prob, int *y);

#endif