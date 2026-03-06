#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstddef>

#include <cuda_runtime.h>

namespace {

inline bool in_bounds(int x, int y, int rows, int cols) {
    return x >= 0 && x < rows && y >= 0 && y < cols;
}

inline float host_at(const float* mat, int x, int y, int rows, int cols) {
    if (!in_bounds(x, y, rows, cols)) {
        return 0.0f;
    }
    const std::size_t idx =
        static_cast<std::size_t>(x) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(y);
    return mat[idx];
}

__global__ void f_siggen(const float* A, const float* B, float* C, int rows, int cols) {
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int bdx = static_cast<int>(blockDim.x);
    const int bdy = static_cast<int>(blockDim.y);

    const int block_y0 = static_cast<int>(blockIdx.x * blockDim.x);
    const int block_x0 = static_cast<int>(blockIdx.y * blockDim.y);
    const int y = block_y0 + tx;
    const int x = block_x0 + ty;
    const bool in = (x < rows && y < cols);

    extern __shared__ float shmem[];
    float* shA = shmem;  // (bdy + 2) x bdx
    float* shB = shA + static_cast<std::size_t>(bdy + 2) * static_cast<std::size_t>(bdx);  // bdy x (bdx + 2)

    // A center tile.
    if (in) {
        const std::size_t idx =
            static_cast<std::size_t>(x) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(y);
        shA[static_cast<std::size_t>(ty + 1) * static_cast<std::size_t>(bdx) + static_cast<std::size_t>(tx)] = A[idx];
    } else {
        shA[static_cast<std::size_t>(ty + 1) * static_cast<std::size_t>(bdx) + static_cast<std::size_t>(tx)] = 0.0f;
    }

    // A halo rows (x-1 and x+1).
    if (ty == 0) {
        const int gx = block_x0 - 1;
        const int gy = block_y0 + tx;
        float v = 0.0f;
        if (gx >= 0 && gy < cols) {
            v = A[static_cast<std::size_t>(gx) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(gy)];
        }
        shA[static_cast<std::size_t>(tx)] = v;
    }
    if (ty == bdy - 1) {
        const int gx = block_x0 + bdy;
        const int gy = block_y0 + tx;
        float v = 0.0f;
        if (gx < rows && gy < cols) {
            v = A[static_cast<std::size_t>(gx) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(gy)];
        }
        shA[static_cast<std::size_t>(bdy + 1) * static_cast<std::size_t>(bdx) + static_cast<std::size_t>(tx)] = v;
    }

    // B center tile.
    if (in) {
        const std::size_t idx =
            static_cast<std::size_t>(x) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(y);
        shB[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx + 2) + static_cast<std::size_t>(tx + 2)] = B[idx];
    } else {
        shB[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx + 2) + static_cast<std::size_t>(tx + 2)] = 0.0f;
    }

    // B halo columns (y-2 and y-1).
    if (tx < 2) {
        const int gy = block_y0 + tx - 2;
        const int gx = block_x0 + ty;
        float v = 0.0f;
        if (gx < rows && gy >= 0 && gy < cols) {
            v = B[static_cast<std::size_t>(gx) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(gy)];
        }
        shB[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx + 2) + static_cast<std::size_t>(tx)] = v;
    }

    __syncthreads();

    if (!in) {
        return;
    }

    const float a_xm1 = shA[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx) + static_cast<std::size_t>(tx)];
    const float a_x = shA[static_cast<std::size_t>(ty + 1) * static_cast<std::size_t>(bdx) + static_cast<std::size_t>(tx)];
    const float a_xp1 = shA[static_cast<std::size_t>(ty + 2) * static_cast<std::size_t>(bdx) + static_cast<std::size_t>(tx)];

    const float b_ym2 = shB[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx + 2) + static_cast<std::size_t>(tx)];
    const float b_ym1 = shB[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx + 2) + static_cast<std::size_t>(tx + 1)];
    const float b_y = shB[static_cast<std::size_t>(ty) * static_cast<std::size_t>(bdx + 2) + static_cast<std::size_t>(tx + 2)];

    const std::size_t out_idx =
        static_cast<std::size_t>(x) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(y);
    C[out_idx] = a_xm1 + a_x + a_xp1 - b_ym2 - b_ym1 - b_y;
}

void print_error_and_exit(const char* msg) {
    std::printf("Error: %s\n", msg);
    std::exit(EXIT_FAILURE);
}

void print_cuda_error_and_exit(const char* context, cudaError_t err) {
    std::printf("Error: %s: %s\n", context, cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
}

#define CHECK_CUDA(call)                                    \
    do {                                                    \
        cudaError_t _err = (call);                          \
        if (_err != cudaSuccess) {                          \
            print_cuda_error_and_exit(#call, _err);         \
        }                                                   \
    } while (0)

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        print_error_and_exit("usage: ./siggen <rows> <cols>");
    }

    char* end_rows = nullptr;
    char* end_cols = nullptr;
    const long parsed_rows = std::strtol(argv[1], &end_rows, 10);
    const long parsed_cols = std::strtol(argv[2], &end_cols, 10);
    if (*argv[1] == '\0' || *argv[2] == '\0' ||
        (end_rows && *end_rows != '\0') || (end_cols && *end_cols != '\0') ||
        parsed_rows <= 0 || parsed_cols <= 0) {
        print_error_and_exit("rows and cols must be positive integers");
    }

    const int rows = static_cast<int>(parsed_rows);
    const int cols = static_cast<int>(parsed_cols);
    if (static_cast<long>(rows) != parsed_rows || static_cast<long>(cols) != parsed_cols) {
        print_error_and_exit("rows/cols out of int range");
    }

    const std::size_t total_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (cols != 0 && total_elems / static_cast<std::size_t>(cols) != static_cast<std::size_t>(rows)) {
        print_error_and_exit("rows*cols overflow");
    }
    const std::size_t bytes = total_elems * sizeof(float);

    float* h_A = nullptr;
    float* h_B = nullptr;
    float* h_dC = nullptr;
    // float* h_hC = nullptr;
    cudaError_t host_alloc_err = cudaSuccess;
    host_alloc_err = cudaMallocHost(&h_A, bytes);
    if (host_alloc_err != cudaSuccess) {
        print_cuda_error_and_exit("cudaMallocHost(h_A)", host_alloc_err);
    }
    host_alloc_err = cudaMallocHost(&h_B, bytes);
    if (host_alloc_err != cudaSuccess) {
        CHECK_CUDA(cudaFreeHost(h_A));
        print_cuda_error_and_exit("cudaMallocHost(h_B)", host_alloc_err);
    }
    host_alloc_err = cudaMallocHost(&h_dC, bytes);
    if (host_alloc_err != cudaSuccess) {
        CHECK_CUDA(cudaFreeHost(h_A));
        CHECK_CUDA(cudaFreeHost(h_B));
        print_cuda_error_and_exit("cudaMallocHost(h_dC)", host_alloc_err);
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const std::size_t idx =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(j);
            h_A[idx] = static_cast<float>((i + j) % 100) / 2.0f;
            h_B[idx] = 3.25f * static_cast<float>((i + j) % 100);
        }
    }

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));

    cudaEvent_t total_start, total_end;
    cudaEvent_t h2d_start, h2d_end;
    cudaEvent_t kernel_start, kernel_end;
    cudaEvent_t d2h_start, d2h_end;
    cudaStream_t stream;

    CHECK_CUDA(cudaEventCreate(&total_start));
    CHECK_CUDA(cudaEventCreate(&total_end));
    CHECK_CUDA(cudaEventCreate(&h2d_start));
    CHECK_CUDA(cudaEventCreate(&h2d_end));
    CHECK_CUDA(cudaEventCreate(&kernel_start));
    CHECK_CUDA(cudaEventCreate(&kernel_end));
    CHECK_CUDA(cudaEventCreate(&d2h_start));
    CHECK_CUDA(cudaEventCreate(&d2h_end));
    CHECK_CUDA(cudaStreamCreate(&stream));

    CHECK_CUDA(cudaEventRecord(total_start, stream));

    CHECK_CUDA(cudaEventRecord(h2d_start, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_A, h_A, bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_B, h_B, bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaEventRecord(h2d_end, stream));

    dim3 block(32, 8);
    dim3 grid(
        static_cast<unsigned int>((cols + block.x - 1) / block.x),
        static_cast<unsigned int>((rows + block.y - 1) / block.y));
    const std::size_t shared_bytes =
        (((static_cast<std::size_t>(block.y) + 2) * static_cast<std::size_t>(block.x)) +
         (static_cast<std::size_t>(block.y) * (static_cast<std::size_t>(block.x) + 2))) * sizeof(float);

    CHECK_CUDA(cudaEventRecord(kernel_start, stream));
    f_siggen<<<grid, block, shared_bytes, stream>>>(d_A, d_B, d_C, rows, cols);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(kernel_end, stream));

    CHECK_CUDA(cudaEventRecord(d2h_start, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_dC, d_C, bytes, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaEventRecord(d2h_end, stream));

    CHECK_CUDA(cudaEventRecord(total_end, stream));
    CHECK_CUDA(cudaEventSynchronize(total_end));

    float total_ms = 0.0f;
    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, total_start, total_end));
    CHECK_CUDA(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
    CHECK_CUDA(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_end));
    CHECK_CUDA(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

    const float epsilon = 1e-4f;
    for (int x = 0; x < rows; ++x) {
        for (int y = 0; y < cols; ++y) {
            const float expected =
                host_at(h_A, x - 1, y, rows, cols) +
                host_at(h_A, x, y, rows, cols) +
                host_at(h_A, x + 1, y, rows, cols) -
                host_at(h_B, x, y - 2, rows, cols) -
                host_at(h_B, x, y - 1, rows, cols) -
                host_at(h_B, x, y, rows, cols);

            const std::size_t idx =
                static_cast<std::size_t>(x) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(y);
            // h_hC[idx] = expected;
            if (std::fabs(h_dC[idx] - expected) > epsilon) {
                std::printf(
                    "Error: mismatch at (%d,%d): expected %.6f got %.6f\n",
                    x, y, expected, h_dC[idx]);
                CHECK_CUDA(cudaEventDestroy(total_start));
                CHECK_CUDA(cudaEventDestroy(total_end));
                CHECK_CUDA(cudaEventDestroy(h2d_start));
                CHECK_CUDA(cudaEventDestroy(h2d_end));
                CHECK_CUDA(cudaEventDestroy(kernel_start));
                CHECK_CUDA(cudaEventDestroy(kernel_end));
                CHECK_CUDA(cudaEventDestroy(d2h_start));
                CHECK_CUDA(cudaEventDestroy(d2h_end));
                CHECK_CUDA(cudaStreamDestroy(stream));
                CHECK_CUDA(cudaFree(d_A));
                CHECK_CUDA(cudaFree(d_B));
                CHECK_CUDA(cudaFree(d_C));
                CHECK_CUDA(cudaFreeHost(h_A));
                CHECK_CUDA(cudaFreeHost(h_B));
                CHECK_CUDA(cudaFreeHost(h_dC));
                // CHECK_CUDA(cudaFreeHost(h_hC));
                return EXIT_FAILURE;
            }
        }
    }

    float c55 = 0.0f;
    if (rows > 5 && cols > 5) {
        c55 = h_dC[static_cast<std::size_t>(5) * static_cast<std::size_t>(cols) + 5];
    }

    std::printf("%.6f %.6f %.6f %.6f %.6f\n",
                total_ms / 1000.0f,
                h2d_ms / 1000.0f,
                kernel_ms / 1000.0f,
                d2h_ms / 1000.0f,
                static_cast<double>(c55));

    CHECK_CUDA(cudaEventDestroy(total_start));
    CHECK_CUDA(cudaEventDestroy(total_end));
    CHECK_CUDA(cudaEventDestroy(h2d_start));
    CHECK_CUDA(cudaEventDestroy(h2d_end));
    CHECK_CUDA(cudaEventDestroy(kernel_start));
    CHECK_CUDA(cudaEventDestroy(kernel_end));
    CHECK_CUDA(cudaEventDestroy(d2h_start));
    CHECK_CUDA(cudaEventDestroy(d2h_end));
    CHECK_CUDA(cudaStreamDestroy(stream));

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    CHECK_CUDA(cudaFreeHost(h_A));
    CHECK_CUDA(cudaFreeHost(h_B));
    CHECK_CUDA(cudaFreeHost(h_dC));
    // CHECK_CUDA(cudaFreeHost(h_hC));
    return EXIT_SUCCESS;
}
