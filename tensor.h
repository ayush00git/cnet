#ifndef TENSOR_H
#define TENSOR_H

typedef double real;     // switch to float for training.
// typedef double real;    // switch to double for gradient checking.

typedef struct {
    int rows, cols;
    real* data;    // element (i, j) lives at data[i * cols + j]; considering a row-major matrix.
} Mat;

Mat mat_alloc(int rows, int cols);
void mat_free(Mat m);
void mat_rand(Mat m, real scale);
void mat_mul(Mat out, Mat a, Mat b);
void mat_add_row(Mat m, Mat b);
void mat_print(Mat m);
void mat_transpose(Mat out, Mat a);
void mat_sum_rows(Mat out, Mat a);
real mat_norm(Mat m);

#endif
