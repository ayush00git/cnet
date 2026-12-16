#include<math.h>
#include<stdlib.h>
#include<assert.h>

#include "tensor.h"

// generates a spiral input X (300, 2) and its true labels y (300 entries).
// 3 classes (spiral arms), 100 points each. Same as CS231n's spiral data,
// but with uniform noise instead of Gaussian.
void generate_spiral_dataset(Mat X, int *y) {
    int N = 100;   // points per class
    int K = 3;     // number of classes
    assert(X.rows == N * K && X.cols == 2);

    for (int j = 0; j < K; j++) {
        for (int i = 0; i < N; i++) {
            float r = (float)i / (N - 1);                                   // radius 0 -> 1
            float noise = 0.2f * (((float)rand() / RAND_MAX) * 2 - 1);     // uniform in [-0.2, 0.2]
            float t = j * 4 + ((float)i / (N - 1)) * 4 + noise;            // angle

            int row = j * N + i;
            X.data[row * X.cols + 0] = r * sinf(t);
            X.data[row * X.cols + 1] = r * cosf(t);
            y[row] = j;
        }
    }
}
