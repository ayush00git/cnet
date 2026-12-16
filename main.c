#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "forward.h"
#include "backward.h"
#include "train.h"

int main() {
    srand(time(NULL));

    // input tensor.
    Mat X = mat_alloc(3, 3);
    float aval[] = {1, 2, 4, 2, 2, 5, 5, 2, 3};
    memcpy(X.data, aval, sizeof(aval));
    mat_print(X);

    // the weight tensor.
    Mat W = mat_alloc(3, 4);
    mat_rand(W, 0.01);
    printf("Weight tensor: \n");
    mat_print(W);
    printf("\n");

    // bias for each.
    Mat b = mat_alloc(1, 4);
    float bval[] = {1, 2, 1, 3};
    memcpy(b.data, bval, sizeof(bval));

    int y[] = {1, 0, 3};

    //  Forward Pass.
    Mat scores = mat_alloc(X.rows, W.cols);
    Mat probs = mat_alloc(scores.rows, scores.cols);

    // Backward Pass.
    Mat dscores = mat_alloc(scores.rows, scores.cols);
    Mat dW = mat_alloc(W.rows, W.cols);
    Mat db = mat_alloc(b.rows, b.cols);

    float lr = 0.1;

    // training loop.
    for(int i = 0; i < 20000; i++) {
        // make a forward pass.
        // compute the scores matrix.
        mat_mul(scores, X, W);
        mat_add_row(scores, b);
        // compute probs for each input using softmax.
        softmax(probs, scores);
        
        // make a backward pass.
        softmax_loss_grad(dscores, probs, y);
        linear_backward(dW, db, X, dscores);

        // perform gradient descent updates.
        sgd_update(W, dW, lr);
        sgd_update(b, db, lr);

        printf("pass %d). Cross Entropy loss: %f\n", (i + 1), cross_entropy_loss(probs, y));
    }

    // let's check the probs tensor. it should have high probabilities
    // on its true class. y = {1, 0, 3};
    printf("\n");
    mat_print(probs);

    mat_free(X);
    mat_free(scores);
    mat_free(probs);
    mat_free(dscores);
    mat_free(dW);
    mat_free(db);
}
