#include<stdio.h>
#include<stdlib.h>
#include<assert.h>
#include<time.h>
#include<string.h>
#include<math.h>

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

// p_j = exp(s_j) / Σ_k exp(s_k)
void mat_softmax_rows(Mat out, Mat scores) {
    assert(out.rows == scores.rows && out.cols == scores.cols);
    for(int i = 0; i < scores.rows; i++) {
        float max = scores.data[i * scores.cols];   // not initalized to 0 because a row could all be -ve numbers as well.
        float sumofexp = 0;
        // find the maximum among a single row.
        for(int j = 0; j < scores.cols; j++) {
            float cls = scores.data[i * scores.cols + j];
            if(max < cls) {
                max = cls;
            }
        }
        // compute the running exponential sum of class score - max in that row.
        for(int j = 0; j < scores.cols; j++) {
            sumofexp += expf(scores.data[i * scores.cols + j] - max);
        }
        // divide each term by its sumofexp to get the softmax output.
        // the sum of rows in out would be = 1.
        for(int j = 0; j < scores.cols; j++) {
            float cls = scores.data[i * scores.cols + j];
            out.data[i * scores.cols + j] = expf(cls - max) / sumofexp;
        }
    }
}

// cross entropy. every input i (row) has a true label y[i].
// y would be a column vector of shape(1, scores.rows);
// Li = -log(p[i][y[i]]). p[i] is the probability of some feature j of a input i.
// take it from the output of softmax. note that y[i] is an index here.
// Total loss is the avg over Li for all N input (all rows).
float cross_entropy_loss(Mat prob, int *y) {
    float Lsum = 0.0;
    for(int i = 0; i < prob.rows; i++) {
        Lsum += -logf(prob.data[i * prob.cols + y[i]]);
    }
    return (Lsum / prob.rows);
}

int main() {

    srand(time(NULL));

    // the input matrix.
    Mat X = mat_alloc(3, 3);
    float aval[] = {1, 2, 4, 2, 2, 5, 5, 2, 3};
    memcpy(X.data, aval, sizeof(aval));

    // the weight matrix.
    Mat W = mat_alloc(3, 4);
    mat_rand(W, 0.01);

    // bias for each.
    Mat b = mat_alloc(1, 4);
    float bval[] = {0, 0, 0, 0};
    memcpy(b.data, bval, sizeof(bval));

    // scores.
    Mat scores = mat_alloc(3, 4);
    mat_mul(scores, X, W);
    mat_add_row(scores, b);

    printf("Scores: X.W + b \n");
    mat_print(scores);

    // softmax probabilities.
    Mat out = mat_alloc(3, 4);
    mat_softmax_rows(out, scores);
    printf("\nAfter applying softmax: \n");
    mat_print(out);

    // cross entropy loss.
    int y[] = {1, 0, 3};
    float loss = cross_entropy_loss(out, y);
    printf("\nCross Entropy loss: %f", loss);

    mat_free(X);
    mat_free(W);
    mat_free(b);
    mat_free(scores);
    mat_free(out);
}
