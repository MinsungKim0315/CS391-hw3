SHELL := /bin/bash -O extglob
CFLAGS += -gencode arch=compute_70,code=sm_70
CFLAGS += --ptxas-options=-v


.PHONY: clean

siggen: siggen.cu
	nvcc $(CFLAGS) siggen.cu -o vecAdd 2>&1 | tee make.out

clean:
	rm -f siggen make.out
