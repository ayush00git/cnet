#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<string.h>

#include "tensor.h"
#include "forward.h"
#include "backward.h"
#include "train.h"
#include "spiral.h"
#include "test.h"

// training a net on a spiral dataset. (cs231n reference).
// going on for a hidden layer.
int main() {
    srand(time(NULL));

    // input tensor.
    Mat X = mat_alloc(300, 2);

    // the weight tensor.
    Mat W1 = mat_alloc(2, 100);
    mat_rand(W1, 0.01);

    // bias.
    Mat b1 = mat_alloc(1, 100);
    float b1val[100] = {0};
    memcpy(b1.data, b1val, sizeof(b1val));

    int y[300];

    // seed the spiral dataset.
    generate_spiral_dataset(X, y);

    //  Forward Pass.
    // [X.W1 + b] -> pre -> ReLU -> h -> [h.W2 + b2] -> scores -> softmax -> probs.
    Mat pre = mat_alloc(X.rows, W1.cols);
    Mat h = mat_alloc(pre.rows, pre.cols);

    Mat W2 = mat_alloc(100, 3);
    mat_rand(W2, 0.01);

    Mat b2 = mat_alloc(1, 3);
    float b2val[3] = {0};
    memcpy(b2.data, b2val, sizeof(b2val));

    Mat scores = mat_alloc(h.rows, W2.cols);
    Mat probs = mat_alloc(scores.rows, scores.cols);

    // Backward Pass.
    Mat dscores = mat_alloc(scores.rows, scores.cols);
    Mat dW2 = mat_alloc(W2.rows, W2.cols);
    Mat db2 = mat_alloc(b2.rows, b2.cols);
    Mat dh = mat_alloc(h.rows, h.cols);
    Mat dW1 = mat_alloc(W1.rows, W1.cols);
    Mat db1 = mat_alloc(b1.rows, b1.cols);
    Mat dpre = mat_alloc(h.rows, h.cols);
    Mat dX = mat_alloc(X.rows, X.cols);

    float lr = 1.0;

    // training loop.
    for(int i = 0; i < 2000; i++) {
        // make a forward pass.
        // compute the pre matrix.
        mat_mul(pre, X, W1);
        mat_add_row(pre, b1);

        // pass through relu.
        relu(h, pre);

        // pass the relu's output `h` to the next layer.
        mat_mul(scores, h, W2);
        mat_add_row(scores, b2);

        // apploy softmax to the scores to get the probs tensor.
        softmax(probs, scores);
        float loss = cross_entropy_loss(probs, y);
        
        // make a backward pass.
        softmax_loss_grad(dscores, probs, y);
        linear_backward(dW2, db2, dh, W2, dscores, h);
        backward_relu(dpre, dh, pre);
        linear_backward(dW1, db1, dX, W1, dpre, X);

        // perform gradient descent updates.
        sgd_update(W2, dW2, lr);
        sgd_update(b2, db2, lr);
        sgd_update(W1, dW1, lr);
        sgd_update(b1, db1, lr);

        float acc = evaluate_accuracy(probs, y);
        if((i % 100) == 0) {
            printf("pass %d). Cross Entropy loss: %f\tModel's Accuracy: %f\n", (i + 1), loss, acc);
        }
    }

    // checking model's prediction on output it never saw.
    float test_accuracy = test_pretrained_model(W1, b1, W2, b2);
    printf("\nTest Accuracy: %f", test_accuracy);
    

    mat_free(pre);
    mat_free(h);
    mat_free(W2);
    mat_free(W1);
    mat_free(b1);
    mat_free(b2);
    mat_free(X);
    mat_free(scores);
    mat_free(probs);
    mat_free(dscores);
    mat_free(dW2);
    mat_free(db2);
    mat_free(dW1);
    mat_free(db1);
    mat_free(dpre);
    mat_free(dh);
    mat_free(dX);
}
