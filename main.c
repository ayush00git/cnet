#include<stdio.h>
#include<stdlib.h>
#include<assert.h>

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
    for(int i = 0; i < m.rows * m.cols; i++) {
        float randf = (float)rand() / (float)RAND_MAX;
        m.data[i] = scale * (randf * 2 - 1);
    }
}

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

void mat_print(Mat a) {
    for(int i = 0; i < a.rows; i++) {
        for(int j = 0; j < a.cols; j++) {
            printf("%.3f\t", a.data[i * a.cols + a.rows]);
        }
    printf("\n");
    }
}

int main() {
    Mat a = mat_alloc(8, 9);
    mat_rand(a, 2.0);
    mat_print(a);
    mat_free(a);
}
