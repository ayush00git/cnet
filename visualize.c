#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "visualize.h"

void save_w1_filters(Mat W1, const char *path) {
    int H = W1.cols;                         // number of hidden units / filters
    int per_row = 10;                        // tiles per row in the grid
    int grid_rows = (H + per_row - 1) / per_row;
    int pad = 1;                             // 1px black gap between tiles
    int tile = 28 + pad;
    int width  = per_row * tile + pad;
    int height = grid_rows * tile + pad;

    unsigned char *img = calloc((size_t)width * height, 1);   // starts all black
    if (!img) { fprintf(stderr, "out of memory\n"); return; }

    for (int j = 0; j < H; j++) {
        // min / max of column j, so each tile uses the full black-to-white range.
        real mn = W1.data[j], mx = W1.data[j];
        for (int p = 0; p < 784; p++) {
            real w = W1.data[p * W1.cols + j];
            if (w < mn) mn = w;
            if (w > mx) mx = w;
        }
        real range = (mx - mn) > 1e-12 ? (mx - mn) : 1;

        int ty = (j / per_row) * tile + pad;   // top-left corner of this tile
        int tx = (j % per_row) * tile + pad;
        for (int p = 0; p < 784; p++) {
            real w = W1.data[p * W1.cols + j];
            int r = p / 28, c = p % 28;
            img[(ty + r) * width + (tx + c)] = (unsigned char)(255 * (w - mn) / range);
        }
    }

    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); free(img); return; }
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(img, 1, (size_t)width * height, f);
    fclose(f);
    free(img);
}
