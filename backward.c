#include "backward.h"
#include "tensor.h"
#include<string.h>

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
