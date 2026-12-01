/* Standalone streaming kernel. Ground truth is bytes moved by completed passes.
   Not Gold, and it does not link the law. */
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void stream_read(const float4* __restrict__ src, unsigned long long n4,
                            unsigned passes, unsigned long long* __restrict__ sink) {
    unsigned long long acc = 0;
    for (unsigned p = 0; p < passes; ++p) {
        for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
             i < n4; i += (unsigned long long)gridDim.x * blockDim.x) {
            float4 v = src[i];
            acc += (unsigned long long)(v.x + v.y + v.z + v.w);
        }
    }
    if (acc == 1) *sink = acc;
}

static void usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s [--mib N] [--sms N] [--threads N] [--passes N]\n"
        "One run. Bytes counted are completed passes times the buffer size.\n",
        argv0);
}

int main(int argc, char** argv) {
    size_t mib = 256;
    int sms = 82;
    int threads = 256;
    unsigned passes = 4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mib") && i + 1 < argc) mib = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--sms") && i + 1 < argc) sms = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--passes") && i + 1 < argc) passes = (unsigned)std::strtoul(argv[++i], nullptr, 10);
        else { usage(argv[0]); return 2; }
    }
    if (mib == 0 || sms < 1 || threads < 32 || passes == 0) { usage(argv[0]); return 2; }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int l2 = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
    size_t bytes = mib * 1024ull * 1024ull;
    bytes -= bytes % sizeof(float4);
    std::printf("device=%s l2_bytes=%d buffer_bytes=%zu sms=%d threads=%d passes=%u\n",
                prop.name, l2, bytes, sms, threads, passes);
    if (l2 > 0 && bytes <= (size_t)l2)
        std::printf("note=buffer_is_not_larger_than_l2\n");

    float4* d = nullptr;
    unsigned long long* sink = nullptr;
    cudaError_t e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) { std::fprintf(stderr, "cudaMalloc=%s\n", cudaGetErrorString(e)); return 1; }
    cudaMalloc(&sink, sizeof(unsigned long long));
    cudaMemset(d, 1, bytes);
    cudaMemset(sink, 0, sizeof(unsigned long long));
    cudaDeviceSynchronize();

    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    stream_read<<<sms, threads>>>(d, bytes / sizeof(float4), passes, sink);
    cudaEventRecord(b);
    e = cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    if (e != cudaSuccess) { std::fprintf(stderr, "kernel=%s\n", cudaGetErrorString(e)); return 1; }

    unsigned long long moved = (unsigned long long)passes * (unsigned long long)bytes;
    double sec = ms / 1e3;
    std::printf("completed_passes=%u bytes=%llu seconds=%.6f bytes_per_s=%.6g\n",
                passes, moved, sec, sec > 0 ? (double)moved / sec : 0.0);
    cudaFree(d);
    cudaFree(sink);
    return 0;
}
