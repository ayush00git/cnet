#include<stdio.h>
#include<stdlib.h>
#include<time.h>

#include "tensor.h"
#include "mnist.h"

int main() {
    srand(time(NULL));
    Mat all = load_mnist_images("mnist_loader/data/MNIST/raw/train-images-idx3-ubyte");
    int n; int *y_all = load_mnist_labels("mnist_loader/data/MNIST/raw/train-labels-idx1-ubyte", &n);
    print_mnist_digit(all, 0, y_all[0]);    // should draw a 5
}
