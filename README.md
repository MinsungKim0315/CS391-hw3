# Assignment 1

Now that you have some familiarity with programming in CUDA, we are going to 
revisit the computation you implemented for the CPU with pthreads in Assignment 1. 
For this assignment you will implement the same computation in CUDA for the GPU. 

## Program Specification

Write a CUDA program that does the following calculations on two input
matrices, `A` and `B`, to generate an output matrix, `C`:

```
C[x,y] = A[x-1,y] + A[x,y] + A[x+1,y] – B[x,y-2] – B[x,y-1] – B[x,y]
```

where out of bound elements should be assumed to be `0`; that is for matrices with m rows and n columns:

```
A[x,y] = 0 and B[x,y] = 0   if x<0, y<0, x>=n, or y>=m
```

All three matrices of type float.

For more detail on how the above matrix coordinates correspond to 1-dimensional memory in C, see the diagram in the Appendix. 
 
Your CUDA program should accept two arguments:

1. An integer specifying the number of rows in the matrices
2. An integer specifying the number of columns in the matrices

Each time the CUDA program is invoked, it shall invoke a GPU kernel
called `f_siggen()`, exactly once to perform the above calculation.
 

Your CUDA program should output 5 numbers on one line terminated with
the newline character and then exit:

```
<total_GPU_time> <CPU_GPU_transfer_time> <kernel_time> <GPU_CPU_transfer_time> <C-value> <nl>

```

Each of these numbers are defined as follows:

- `<total_GPU_time>`: the time in seconds measured from just before
  the first data is transferred to the GPU to right after the last
  data has been transferred back to the CPU.
- `<CPU_GPU_transfer_time>`: the time in seconds it takes to transfer
  the two input matrices to the GPU.
- `<kernel_time>`: the time in seconds it takes the GPU to execute the kernel.
- `<GPU_CPU_transfer_time>`: the time in seconds it takes the GPU to
  transfer the result matrix back to the CPU.
- `<C-value>`: the value of C[5,5].

You ushould use the CUDA Events API to gather your timing numbers.

The numbers should be output with 6 digits of precision ("%.6f"). All
four numbers must be printed on one line and be separated by one
space.

If an error occurs, then your program should output one line starting
with "Error: " followed by a description of the error before exiting.
 
The two input matrices shall be initialized host-side (before copying
them to GPU global memory) as follows:

- `A[i,j] = (float) ((i+j)%100)/2.0;`
- `B[i,j] = (float) 3.25*((i+j)%100);`

The result matrix produced on the GPU, here called `d_C`, should be
copied back to CPU memory (perhaps into `h_dC`) and -- to check
correctness -- should be compared against the result of the same
calculation performed entirely CPU-side (perhaps generating
`h_hC`). Your code must do this comparison, and if there is a
discrepancy, an error message must be output (instead of the numbers).

## Deliverables

Your entire program must be contained within one file and committed as
`siggen.cu`. It should `#include` only standard include files.

Additionally, you should include a log.txt file that documents
each optimization you tried.  Each entry in the log should be composed
of 6  lines:
1. A header line that is the commit id that can be used to build and run the particular
version being documented.
2. Output values that you believe reflect the program performance at this version
with an input of 16384 16384
3. Output values that you believe reflect the program performance at this version
with an input of 32768 8192
4. Output values that you believe reflect the program performance at this version
with an input of 30 8947850
5. a brief sentence describing what optimization this version explores
6. a line that summarizes if you deemed this to be useful or not

Log entries should be separated by at least one blank line

For example the following is an example log entry (note the numbers are made up).

```
commit 8507527ae8783036920feb44a2b134dc82da312d
16384 16384 55.512301 20.111012 20.000101 10.112321 10.2310230
32768 8192 55.512301 20.111012 20.000101 10.112321 10.2310230
30 8947850 55.512301 20.111012 20.000101 10.112321 10.2310230
attempted to coalesce global memory accesses by setting foo to bar
rejected this as it seem to only make things worse
```

With this in mind your git log should typically have commits of your code
followed by commits that are updates to your log that documents the results
of your changes.


## Some Hints

While you are writing the code to initialized the matrices this is only for
convenience.  Your optimizations should not assume anything about the 
input values of the matrices.

Please ensure that your program can correctly handle matrices of the
following sizes: `16,384 x 16,384` (a nice square matrix),
`32,768 x 8,192`, and `30 x 8,947,850` . Your program should take significantly
less than 60 seconds to execute --- when we test your code, we will
cut off your execution after 60 seconds.

Remember that performance of your solution matters. The faster your program
runs, the higher the grade you will receive. Hence, some things you may
want to optimize:

- optimal block size and shape
- coalesced global memory accesses
- thread divergence
- number of `d_C` elements calculated per thread

## Appendix
![](cudamatrixnotation.svg)
