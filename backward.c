#include<string.h>
#include<assert.h>

#include "backward.h"
#include "tensor.h"

// softmax_loss_grad: gradient of the cross-entropy loss with respect to the scores.
//
// dscores[i][j] answers: "if I nudge score s_ij up a little, how much does the
// loss change?" Since the loss only sees W through the scores, this is the first
// link in backprop. We walk backwards from the loss, one link at a time.
//
// Formula:  dL_i/ds_j = p_j - (j == y[i] ? 1 : 0)
//   i.e. take the softmax probs and subtract 1 at the correct class.
//
// Reading it:
//   - correct class: p - 1 is always negative, so raising that score always
//     lowers the loss. Push size is (1 - p): big when the model is wrong,
//     0 when it is already confident and right.
//   - wrong classes: p is always positive, so raising those scores raises the
//     loss. They get pushed down by p: more probability on a wrong class,
//     harder push.
//   - every score gets pushed; the true class differs in DIRECTION (up vs down),
//     not in always having the smallest push.
void softmax_loss_grad(Mat dscores, Mat prob, int *y) {
    assert(dscores.rows == prob.rows && dscores.cols == prob.cols);
    memcpy(dscores.data, prob.data, prob.rows * prob.cols * sizeof(float));

    for(int i = 0; i < dscores.rows; i++) {
        float *truecls = &dscores.data[i * dscores.cols + y[i]];
        *truecls -= 1;
    }

    for(int i = 0; i < dscores.rows; i++) {
        for(int j = 0; j < dscores.cols; j++) {
            dscores.data[i * dscores.cols + j] /= dscores.rows;
        }
    }
}

// linear_backward: gradients of the linear layer  scores = X·W + b
//
// Takes dscores (how the loss reacts to each score) and walks it one link
// further back, to W and b. Chain rule: (how the score reacts to the param)
// × (how the loss reacts to the score).
//
// dW = Xᵀ · dscores      (D×N)·(N×C) = D×C, same shape as W
//   W[d][c] feeds score c of every input, scaled by that input's feature X[n][d].
//   So each input pushes back X[n][d] · dscores[n][c], and since all N inputs
//   share the same W, the pushes add up:  dW[d][c] = Σ_n X[n][d] · dscores[n][c],
//   which is exactly the matmul Xᵀ · dscores.
//   Note: X is fixed input data. Changing W changes the scores, and X decides
//   how much each score moves.
//
// db = sum of the rows of dscores      (1×C), same shape as b
//   b[c] is added straight onto score c of every row (nothing multiplied),
//   so each row pushes back dscores[n][c] and they add up.
//   Rule: whatever was copied in the forward pass (b broadcast to N rows)
//   gets summed in the backward pass.
//
// A gradient always has the same shape as the thing it is the gradient of.
void linear_backward(Mat dW, Mat db, Mat X, Mat dscores) {
    assert(db.rows == 1);

    Mat Xt = mat_alloc(X.cols, X.rows);
    mat_transpose(Xt, X);

    // computing gradient loss wrt to W.
    mat_mul(dW, Xt, dscores);   // dW = Xt . dscore;
    
    // computing gradient loss wrt to b.
    mat_sum_rows(db, dscores);
    mat_free(Xt);
}
