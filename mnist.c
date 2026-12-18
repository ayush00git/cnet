#include <stdio.h>
#include <stdlib.h>

#include "mnist.h"

// reads 4 bytes as a big-endian int (IDX headers are big-endian).
static int read_be_int(FILE *f) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "short read in header\n"); exit(1); }
    return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3];
}

Mat load_mnist_images(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }

    int magic = read_be_int(f);
    if (magic != 2051) { fprintf(stderr, "bad magic %d in %s\n", magic, path); exit(1); }
    int count = read_be_int(f);
    int rows  = read_be_int(f);
    int cols  = read_be_int(f);

    int D = rows * cols;
    size_t total = (size_t)count * D;
    Mat X = mat_alloc(count, D);

    unsigned char *buf = malloc(total);
    if (!buf || fread(buf, 1, total, f) != total) {
        fprintf(stderr, "short read in %s\n", path); exit(1);
    }
    for (size_t k = 0; k < total; k++)
        X.data[k] = buf[k] / 255.0f;

    free(buf);
    fclose(f);
    return X;
}

int *load_mnist_labels(const char *path, int *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }

    int magic = read_be_int(f);
    if (magic != 2049) { fprintf(stderr, "bad magic %d in %s\n", magic, path); exit(1); }
    int count = read_be_int(f);

    unsigned char *buf = malloc(count);
    if (!buf || fread(buf, 1, count, f) != (size_t)count) {
        fprintf(stderr, "short read in %s\n", path); exit(1);
    }
    int *y = malloc(count * sizeof(int));
    for (int i = 0; i < count; i++) y[i] = buf[i];

    free(buf);
    fclose(f);
    *n = count;
    return y;
}

void print_mnist_digit(Mat X, int idx, int label) {
    printf("label: %d\n", label);
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++)
            putchar(X.data[idx * X.cols + r * 28 + c] > 0.5f ? '#' : '.');
        putchar('\n');
    }
}
