#ifndef VISUALIZE_H
#define VISUALIZE_H
#include "tensor.h"

// writes each column of W1 (784 weights) as a 28x28 tile in a grid, saved as a PGM image.
void save_w1_filters(Mat W1, const char *path);

#endif
