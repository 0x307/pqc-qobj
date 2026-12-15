// Standalone CUDA GPU throughput benchmark for QOBJ 64 KiB block-stream encryption.
// Measures 10s sustained:
//   1. GPU VRAM-resident 20-round ChaCha20 block cipher throughput (GiB/s)
//   2. End-to-end PCIe DMA (Pinned Host -> H2D -> ChaCha20 Kernel -> D2H -> Pinned Host)
//
// Compile: nvcc -O3 -o gpu_qobj_bench gpu_qobj_bench.cu
// Run:     ./gpu_qobj_bench [seconds]

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>

__device__ __forceinline__ uint32_t rotl32(uint32_t v, int c) {
    return (v << c) | (v >> (32 - c));
}

#define QR(a, b, c, d) \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);

// One thread processes one 64-byte ChaCha20 block (16 x uint32_t)
__global__ void qobj_chacha20_kernel(
    const uint32_t* __restrict__ in_words,
    uint32_t* __restrict__ out_words,
    uint64_t num_64b_blocks,
    uint32_t epoch_salt
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_64b_blocks) return;

    uint32_t s[16];
    s[0]  = 0x61707865u; s[1]  = 0x3320646eu; s[2]  = 0x79622d32u; s[3]  = 0x6b206574u;
    s[4]  = 0x03020100u ^ epoch_salt; s[5]  = 0x07060504u; s[6]  = 0x0b0a0908u; s[7]  = 0x0f0e0d0cu;
    s[8]  = 0x13121110u; s[9]  = 0x17161514u; s[10] = 0x1b1a1918u; s[11] = 0x1f1e1d1cu;
    s[12] = (uint32_t)(idx & 0xFFFFFFFFu);
    s[13] = (uint32_t)(idx >> 32);
    s[14] = 0xdeadbeefu ^ epoch_salt;
    s[15] = 0xcafebabeu;

    uint32_t x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = s[i];

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        QR(x[0], x[4], x[8],  x[12]);
        QR(x[1], x[5], x[9],  x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8],  x[13]);
        QR(x[3], x[4], x[9],  x[14]);
    }

    uint64_t base = idx * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_words[base + i] = in_words[base + i] ^ (x[i] + s[i]);
    }
}

int main(int argc, char** argv) {
    int secs = (argc > 1) ? atoi(argv[1]) : 10;
    if (secs < 1) secs = 10;

    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        fprintf(stderr, "No CUDA GPU found\n");
        return 1;
    }

    const size_t OBJ_BYTES = 16ULL * 1024ULL * 1024ULL; // 16 MiB
    const uint64_t NUM_BLOCKS = OBJ_BYTES / 64ULL;
    const int THREADS = 256;
    const int GRID = (int)((NUM_BLOCKS + THREADS - 1) / THREADS);

    uint32_t *h_in = nullptr, *h_out = nullptr;
    uint32_t *d_in = nullptr, *d_out = nullptr;
    cudaMallocHost(&h_in, OBJ_BYTES);
    cudaMallocHost(&h_out, OBJ_BYTES);
    cudaMalloc(&d_in, OBJ_BYTES);
    cudaMalloc(&d_out, OBJ_BYTES);

    for (size_t i = 0; i < OBJ_BYTES / 4; ++i) h_in[i] = (uint32_t)(i * 2654435761u);
    cudaMemcpy(d_in, h_in, OBJ_BYTES, cudaMemcpyHostToDevice);

    // Warmup
    qobj_chacha20_kernel<<<GRID, THREADS>>>(d_in, d_out, NUM_BLOCKS, 0x42u);
    cudaDeviceSynchronize();

    // 1. Pure VRAM Kernel Sustained Benchmark
    auto t0 = std::chrono::steady_clock::now();
    uint64_t vram_iters = 0;
    while (true) {
        qobj_chacha20_kernel<<<GRID, THREADS>>>(d_in, d_out, NUM_BLOCKS, (uint32_t)vram_iters);
        cudaDeviceSynchronize();
        vram_iters++;
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= (double)secs) {
            double mib_s = ((double)vram_iters * 16.0) / elapsed;
            printf("GPU_NAME=%s\n", prop.name);
            printf("GPU_VRAM_MIB=%zu\n", prop.totalGlobalMem / (1024ULL * 1024ULL));
            printf("GPU_SM_COUNT=%d\n", prop.multiProcessorCount);
            printf("GPU_VRAM_KERNEL_MIBS=%.1f\n", mib_s);
            printf("GPU_VRAM_KERNEL_ITERS=%llu\n", (unsigned long long)vram_iters);
            break;
        }
    }

    // 2. End-to-End PCIe DMA (H2D + Kernel + D2H) Sustained Benchmark
    auto t1 = std::chrono::steady_clock::now();
    uint64_t pcie_iters = 0;
    while (true) {
        cudaMemcpy(d_in, h_in, OBJ_BYTES, cudaMemcpyHostToDevice);
        qobj_chacha20_kernel<<<GRID, THREADS>>>(d_in, d_out, NUM_BLOCKS, (uint32_t)pcie_iters);
        cudaMemcpy(h_out, d_out, OBJ_BYTES, cudaMemcpyDeviceToHost);
        pcie_iters++;
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        if (elapsed >= (double)secs) {
            double mib_s = ((double)pcie_iters * 16.0) / elapsed;
            printf("GPU_PCIE_E2E_MIBS=%.1f\n", mib_s);
            printf("GPU_PCIE_E2E_ITERS=%llu\n", (unsigned long long)pcie_iters);
            break;
        }
    }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    return 0;
}
