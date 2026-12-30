/* Separate CUDA neighbour. The controller does not command this program.
 *
 *   make neighbour
 *   ./build/neighbour [seconds] [--delay SEC] [--blocks N] [--threads N] [--csv PATH]
 *
 * A persistent FMA kernel runs for the requested seconds. Every 100 ms the
 * host prints finished block-passes per second and a %smid histogram of the
 * passes in that window. --delay waits that many seconds before the launch.
 */
#include <cuda_runtime.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define NEIGHBOUR_SMS 128
#define NEIGHBOUR_ROUNDS 256
#define NEIGHBOUR_REPORT_NS 100000000ULL
#define NEIGHBOUR_GAP_SAMPLE_US 500

__device__ float neighbour_sink;

__device__ __forceinline__ unsigned long long neighbour_now_ns(void) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ unsigned int neighbour_smid(void) {
    unsigned int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    return sm;
}

__global__ void neighbour_kernel(volatile unsigned int* stop,
                                 unsigned long long* pulses,
                                 unsigned long long* hist,
                                 int rounds) {
    const unsigned int sm = neighbour_smid();
    float acc = 0.13f + 0.001f * (float)(threadIdx.x + 1);
    const float a = 1.0001f;
    const float b = 0.0003f + 0.00001f * (float)(sm & 31);

    while (!*stop) {
        for (int r = 0; r < rounds; r++) {
            acc = __fmaf_rn(acc, a, b);
            acc = __fmaf_rn(acc, a, b);
            acc = __fmaf_rn(acc, a, b);
            acc = __fmaf_rn(acc, a, b);
        }
        if (threadIdx.x == 0) {
            atomicAdd(pulses, 1ULL);
            if (sm < NEIGHBOUR_SMS) atomicAdd(&hist[sm], 1ULL);
        }
        if (acc > 1.0e20f) neighbour_sink = acc;
    }
    if (threadIdx.x == 0 && acc == 12345.0f) neighbour_sink = acc;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die_cuda(const char* what, cudaError_t err) {
    fprintf(stderr, "[NEIGHBOUR] %s: %s\n", what, cudaGetErrorString(err));
    exit(1);
}

static int parse_int(const char* s, int fallback) {
    char* end = NULL;
    long v;
    if (!s || !*s) return fallback;
    errno = 0;
    v = strtol(s, &end, 10);
    if (errno || end == s || v <= 0 || v > 1000000) return fallback;
    return (int)v;
}

static double parse_double(const char* s, double fallback) {
    char* end = NULL;
    double v;
    if (!s || !*s) return fallback;
    errno = 0;
    v = strtod(s, &end);
    if (errno || end == s || v < 0.0 || v > 3600.0) return fallback;
    return v;
}

static void print_hist(FILE* out, const unsigned long long* hist, unsigned long long* used) {
    int n = 0;
    *used = 0;
    for (int sm = 0; sm < NEIGHBOUR_SMS; sm++) {
        if (hist[sm] == 0ULL) continue;
        if (n) fputc(',', out);
        fprintf(out, "%d:%llu", sm, (unsigned long long)hist[sm]);
        n++;
        (*used)++;
    }
    if (n == 0) fputc('-', out);
}

int main(int argc, char** argv) {
    int seconds = 10;
    double delay_s = 0.0;
    int blocks = 336;
    int threads = 256;
    const char* csv_path = NULL;
    int argi = 1;

    if (argc >= 2 && argv[1][0] != '-') {
        seconds = parse_int(argv[1], 10);
        argi = 2;
    }
    for (int i = argi; i < argc; i++) {
        if (strcmp(argv[i], "--delay") == 0 && i + 1 < argc) {
            delay_s = parse_double(argv[++i], 0.0);
        } else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            blocks = parse_int(argv[++i], 336);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = parse_int(argv[++i], 256);
        } else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [seconds] [--delay SEC] [--blocks N] [--threads N] [--csv PATH]\n",
                   argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[NEIGHBOUR] unknown argument %s\n", argv[i]);
            return 1;
        }
    }
    if (threads < 32) threads = 32;
    if (threads > 1024) threads = 1024;
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;

    printf("[NEIGHBOUR] seconds=%d delay=%.3f blocks=%d threads=%d rounds=%d\n",
           seconds, delay_s, blocks, threads, NEIGHBOUR_ROUNDS);
    fflush(stdout);

    if (delay_s > 0.0) {
        struct timespec req;
        req.tv_sec = (time_t)delay_s;
        req.tv_nsec = (long)((delay_s - (double)req.tv_sec) * 1e9);
        nanosleep(&req, NULL);
    }

    unsigned int* h_stop = NULL;
    unsigned long long* h_pulses = NULL;
    unsigned long long* h_hist = NULL;
    unsigned int* d_stop = NULL;
    unsigned long long* d_pulses = NULL;
    unsigned long long* d_hist = NULL;
    cudaError_t err;

    err = cudaHostAlloc((void**)&h_stop, sizeof(unsigned int), cudaHostAllocMapped);
    if (err != cudaSuccess) die_cuda("stop map", err);
    err = cudaHostAlloc((void**)&h_pulses, sizeof(unsigned long long), cudaHostAllocMapped);
    if (err != cudaSuccess) die_cuda("pulse map", err);
    err = cudaHostAlloc((void**)&h_hist, NEIGHBOUR_SMS * sizeof(unsigned long long),
                        cudaHostAllocMapped);
    if (err != cudaSuccess) die_cuda("hist map", err);
    err = cudaHostGetDevicePointer((void**)&d_stop, h_stop, 0);
    if (err != cudaSuccess) die_cuda("stop ptr", err);
    err = cudaHostGetDevicePointer((void**)&d_pulses, h_pulses, 0);
    if (err != cudaSuccess) die_cuda("pulse ptr", err);
    err = cudaHostGetDevicePointer((void**)&d_hist, h_hist, 0);
    if (err != cudaSuccess) die_cuda("hist ptr", err);

    *h_stop = 0u;
    *h_pulses = 0ULL;
    memset(h_hist, 0, NEIGHBOUR_SMS * sizeof(unsigned long long));

    cudaStream_t stream;
    err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) die_cuda("stream", err);

    FILE* csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) {
            fprintf(stderr, "[NEIGHBOUR] cannot open %s\n", csv_path);
            return 1;
        }
        fprintf(csv, "t_ms,pulses,d_pulses,rate,sms_used,hist\n");
    }

    neighbour_kernel<<<blocks, threads, 0, stream>>>(d_stop, d_pulses, d_hist, NEIGHBOUR_ROUNDS);
    err = cudaGetLastError();
    if (err != cudaSuccess) die_cuda("launch", err);

    const double t0 = now_s();
    double last_report = t0;
    double next_report = t0 + 0.100;
    unsigned long long prev_pulses = 0ULL;
    unsigned long long prev_hist[NEIGHBOUR_SMS];
    memset(prev_hist, 0, sizeof prev_hist);
    unsigned long long max_gap_ns = 0ULL;
    unsigned long long last_change_ns = 0ULL;
    unsigned long long last_seen = 0ULL;
    int first_pulse = 0;
    unsigned long long total_hist[NEIGHBOUR_SMS];
    memset(total_hist, 0, sizeof total_hist);

    printf("[NEIGHBOUR] launched\n");
    fflush(stdout);

    while (now_s() - t0 < (double)seconds) {
        usleep(NEIGHBOUR_GAP_SAMPLE_US);
        unsigned long long pulses = *h_pulses;
        unsigned long long now_ns = (unsigned long long)((now_s() - t0) * 1e9);
        if (pulses != last_seen) {
            if (first_pulse) {
                unsigned long long gap = now_ns - last_change_ns;
                if (gap > max_gap_ns) max_gap_ns = gap;
            }
            last_seen = pulses;
            last_change_ns = now_ns;
            first_pulse = 1;
        } else if (first_pulse) {
            unsigned long long gap = now_ns - last_change_ns;
            if (gap > max_gap_ns) max_gap_ns = gap;
        }

        double now = now_s();
        double elapsed = now - t0;
        if (now + 1e-6 >= next_report) {
            unsigned long long window_hist[NEIGHBOUR_SMS];
            unsigned long long used = 0;
            unsigned long long d_pulses_win = pulses - prev_pulses;
            double dt = now - last_report;
            if (dt < 1e-6) dt = 1e-6;
            for (int sm = 0; sm < NEIGHBOUR_SMS; sm++) {
                unsigned long long cur = h_hist[sm];
                window_hist[sm] = cur - prev_hist[sm];
                prev_hist[sm] = cur;
                total_hist[sm] = cur;
            }
            printf("[NEIGHBOUR] t_ms=%.0f pulses=%llu d=%llu rate=%.1f sms=",
                   elapsed * 1000.0, pulses, d_pulses_win, (double)d_pulses_win / dt);
            print_hist(stdout, window_hist, &used);
            printf(" used=%llu\n", used);
            fflush(stdout);
            if (csv) {
                fprintf(csv, "%.0f,%llu,%llu,%.3f,%llu,\"",
                        elapsed * 1000.0, pulses, d_pulses_win,
                        (double)d_pulses_win / dt, used);
                print_hist(csv, window_hist, &used);
                fprintf(csv, "\"\n");
            }
            prev_pulses = pulses;
            last_report = now;
            next_report += 0.100;
        }
    }

    *h_stop = 1u;
    __sync_synchronize();
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) die_cuda("sync", err);

    double held = now_s() - t0;
    unsigned long long total = *h_pulses;
    unsigned long long used = 0;
    for (int sm = 0; sm < NEIGHBOUR_SMS; sm++) total_hist[sm] = h_hist[sm];
    printf("[NEIGHBOUR] total pulses=%llu held=%.3f rate=%.1f max_gap_us=%.0f sms=",
           total, held, held > 0.0 ? (double)total / held : 0.0, (double)max_gap_ns / 1000.0);
    print_hist(stdout, total_hist, &used);
    printf(" used=%llu\n", used);
    fflush(stdout);

    if (csv) fclose(csv);
    cudaStreamDestroy(stream);
    cudaFreeHost(h_hist);
    cudaFreeHost(h_pulses);
    cudaFreeHost(h_stop);
    return 0;
}
