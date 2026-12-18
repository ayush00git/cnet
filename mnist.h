#ifndef MNIST_H
#define MNIST_H

#include "tensor.h"

Mat load_mnist_images(const char *path);            // count × 784, pixels in [0, 1]
int *load_mnist_labels(const char *path, int *n);   // malloc'd, sets *n = count
void print_mnist_digit(Mat X, int idx, int label);  // ASCII preview of one image

#endif
