# make             build both nets
# make spiral      build and run the spiral net
# make 2layernet   build and run the MNIST net
# make clean       remove the binaries

CFLAGS = -O2 -Wall -Wextra -I.
LDLIBS = -lm

NETS = spiral 2layernet
SRC  = $(wildcard *.c)
HDR  = $(wildcard *.h)

all: $(NETS:%=build/%)

build/%: %/main.c $(SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(filter %.c,$^) -o $@ $(LDLIBS)

$(NETS): %: build/%
	./build/$@

clean:
	rm -rf build

.PHONY: all clean $(NETS)
