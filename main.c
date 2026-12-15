#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "forward.h"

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
    softmax(out, scores);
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
