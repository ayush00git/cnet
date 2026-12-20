#include<stdlib.h>
#include<stdio.h>
#include<assert.h>
#include<math.h>

#include "tensor.h"

Mat mat_alloc(int rows, int cols) {
    Mat m;

    m.rows = rows;
    m.cols = cols;

    // allocate a contigous block on the heap.
    m.data = malloc(rows * cols * sizeof(real));

    if(m.data == NULL) {
        m.rows = 0;
        m.cols = 0;
        return m;
    }
    return m;
}

void mat_free(Mat m) {
    free(m.data);
}

// values should fall in [-scale, +scale] range.
// for weight initialization.
void mat_rand(Mat m, real scale) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            real randf = (real)rand() / (real)RAND_MAX;
            m.data[i * m.cols + j] = scale * (randf * 2 - 1);
        }
    }
}

// class scores = X.W + b
// dot product.
void mat_mul(Mat out, Mat a, Mat b) {
    assert(a.cols == b.rows);
    assert(out.rows == a.rows);
    assert(out.cols == b.cols);

    for(int i = 0; i < a.rows; i++) {
        for(int j = 0; j < b.cols; j++) {
            real sum = 0;
            for(int k = 0; k < a.cols; k++) {
                sum += a.data[i * a.cols + k] * b.data[k * b.cols + j];
            }
            out.data[i * out.cols + j] = sum;
        }
    }
}

// adding the bias part, PyTorch does it silently through broadcasting.
// b is of shape (1, C) where C is number of classes. i.e 1 bias per class.
void mat_add_row(Mat m, Mat b) {
    assert(b.rows == 1);
    assert(m.cols == b.cols);

    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            m.data[i * m.cols + j] += b.data[j];
        }
    }
}

void mat_print(Mat a) {
    for(int i = 0; i < a.rows; i++) {
        for(int j = 0; j < a.cols; j++) {
            printf("%f\t", a.data[i * a.cols + j]);
        }
    printf("\n");
    }
}

// mat_transpose: computes the transpose of a give tensor.
void mat_transpose(Mat out, Mat a) {
    assert(out.rows == a.cols && out.cols == a.rows);

    for(int i = 0; i < out.rows; i++) {
        for(int j = 0; j < out.cols; j++) {
            out.data[i * out.cols + j] = a.data[j * a.cols + i];
        }
    }
}

// mat_sum_rows: computes the sum of all rows and outputs a tensor of shape (1, C).
void mat_sum_rows(Mat out, Mat a) {
    assert(out.rows == 1 && out.cols == a.cols);
    for(int i = 0; i < out.cols; i++) {
        real sumOverColumn = 0.0;
        for(int j = 0; j < a.rows; j++) {
            sumOverColumn += a.data[i + j * a.cols];
        }
        out.data[i] = sumOverColumn;
    }
}

// mat_norm: computes square root of sum of squares of terms of the tensor.
real mat_norm(Mat m) {
    real norm = 0.0;
    for(int i = 0; i < m.rows * m.cols; i++) {
        norm += (m.data[i] * m.data[i]);
    }
    return sqrt(norm);
}
