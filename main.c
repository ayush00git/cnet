#include<stdio.h>
#include<stdlib.h>
#include<assert.h>
#include<time.h>
#include<string.h>

typedef struct {
    int rows, cols;
    float* data;    // element (i, j) lives at data[i * cols + j]; considering a row-major matrix.
} Mat;

Mat mat_alloc(int rows, int cols) {
    Mat m;

    m.rows = rows;
    m.cols = cols;

    // allocate a contigous block on the heap.
    m.data = malloc(rows * cols * sizeof(float));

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
void mat_rand(Mat m, float scale) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            float randf = (float)rand() / (float)RAND_MAX;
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
            float sum = 0;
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

int main() {

    srand(time(NULL));

    // the input matrix.
    Mat X = mat_alloc(2, 3);
    float aval[] = {1, 2, 4, 2, 2, 5};
    memcpy(X.data, aval, sizeof(aval));

    // the weight matrix.
    Mat W = mat_alloc(3, 2);
    mat_rand(W, 0.01);

    // bias for each.
    Mat b = mat_alloc(1, 2);
    float bval[] = {1, 2};
    memcpy(b.data, bval, sizeof(bval));

    // scores.
    Mat scores = mat_alloc(2, 2);
    mat_mul(scores, X, W);
    mat_add_row(scores, b);

    mat_print(scores);

    mat_free(X);
    mat_free(W);
    mat_free(b);
    mat_free(scores);
}
