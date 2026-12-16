#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "forward.h"
#include "backward.h"
#include "test.h"

int main() {

    srand(time(NULL));

    // the input matrix.
    Mat X = mat_alloc(3, 3);
    float aval[] = {1, 2, 4, 2, 2, 5, 5, 2, 3};
    memcpy(X.data, aval, sizeof(aval));
    mat_print(X);

    // the weight matrix.
    Mat W = mat_alloc(3, 4);
    mat_rand(W, 0.01);
    printf("W matrix: \n");
    mat_print(W);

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
    Mat prob = mat_alloc(3, 4);
    softmax(prob, scores);
    printf("\nAfter applying softmax: \n");
    mat_print(prob);

    // cross entropy loss.
    int y[] = {1, 0, 3};
    float loss = cross_entropy_loss(prob, y);
    printf("\nCross Entropy loss: %f\n", loss);

    // Backward Pass.
    //
    // not a good thing to do ->
    Mat dscores = mat_alloc(3, 4);
    softmax_loss_grad(dscores, prob, y);

    printf("Softmax loss gradient: \n");
    mat_print(dscores);

    Mat db = mat_alloc(b.rows, b.cols);
    Mat dW = mat_alloc(W.rows, W.cols);
    
    linear_backward(dW, db, X, dscores);
    printf("\nLoss Gradient wrt to W: \n");
    mat_print(dW);
    printf("\nLoss Gradient wrt to b: \n");
    mat_print(db);

    Mat num_grad = mat_alloc(W.rows, W.cols);
    float h = 0.001;
    test_weight_grad(num_grad, X, W, b, y, h);
    printf("\nNumerical Gradient: \n");
    mat_print(num_grad);

    mat_free(db);
    mat_free(dW);
    mat_free(X);
    mat_free(W);
    mat_free(b);
    mat_free(scores);
    mat_free(prob);
}
