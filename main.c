#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "forward.h"
#include "backward.h"
#include "train.h"
#include "spiral.h"

// training a net on a spiral dataset. (cs231n reference).
int main() {
    srand(time(NULL));

    // input tensor.
    Mat X = mat_alloc(300, 2);

    // the weight tensor.
    Mat W = mat_alloc(2, 3);
    mat_rand(W, 0.01);
    printf("Weight tensor: \n");
    mat_print(W);
    printf("\n");

    // bias for each.
    Mat b = mat_alloc(1, 3);
    float bval[] = {1, 2, 1};
    memcpy(b.data, bval, sizeof(bval));

    int y[300];

    // seed the spiral dataset.
    generate_spiral_dataset(X, y);

    //  Forward Pass.
    Mat scores = mat_alloc(X.rows, W.cols);
    Mat probs = mat_alloc(scores.rows, scores.cols);

    // Backward Pass.
    Mat dscores = mat_alloc(scores.rows, scores.cols);
    Mat dW = mat_alloc(W.rows, W.cols);
    Mat db = mat_alloc(b.rows, b.cols);

    float lr = 1.0;

    // training loop.
    for(int i = 0; i < 2000; i++) {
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

        float acc = evaluate_accuracy(probs, y);
        if((i % 100) == 0) {
            printf("pass %d). Cross Entropy loss: %f\tModel's Accuracy: %f\nc", (i + 1), cross_entropy_loss(probs, y), acc);
        }
    }

    mat_free(X);
    mat_free(scores);
    mat_free(probs);
    mat_free(dscores);
    mat_free(dW);
    mat_free(db);
}
