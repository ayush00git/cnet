#ifndef FORWARD_H
#define FORWARD_H
#include "tensor.h"

void softmax(Mat out, Mat scores);
real cross_entropy_loss(Mat prob, int *y);
real forward_loss(Mat X, Mat W, Mat b, int *y);
void relu(Mat out, Mat in);

#endif