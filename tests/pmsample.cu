/* Out-of-process CUPTI PM Sampling reader. Test only. Not linked into Gold.
   Metric names are passed in. Defaults are names ncu lists for GB203 under
   --query-metrics-collection pmsampling. The kernel is not touched. */
#include <cuda.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_result.h>
#include <cupti_target.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char* cupti_str(CUptiResult r) {
    const char* s = nullptr;
    cuptiGetResultString(r, &s);
    return s ? s : "";
}

__global__ void pm_stamp(unsigned long long* p) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = t;
}

static unsigned long long host_mono_ns(void) {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}

static unsigned long long read_stamp(unsigned long long* d) {
    pm_stamp<<<1, 1>>>(d);
    cudaDeviceSynchronize();
    unsigned long long v = 0;
    cudaMemcpy(&v, d, sizeof v, cudaMemcpyDeviceToHost);
    return v;
}

struct Opt {
    uint64_t interval_ns = 100000;          /* 100 us */
    double seconds = 2.0;
    size_t hw_bytes = 512ull * 1024ull * 1024ull;
    uint32_t max_samples = 8192;
    int summary = 0;
    std::string output;
    std::vector<std::string> metric_store;
    std::vector<const char*> metrics;
};

static void usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s --output PATH [--interval-ns N] [--seconds S] [--hw-buffer BYTES]\n"
        "          [--max-samples N] [--metrics name,name,...] [--summary]\n"
        "seconds 0 waits for SIGINT. --summary keeps spacing and overflow in the .meta\n"
        "file and does not write one CSV row per sample. Default metrics are the GB203 PM Sampling names\n"
        "sm__inst_issued.sum, sm__cycles_active.sum, and\n"
        "dram__throughput.sum.pct_of_peak_sustained_elapsed.\n"
        "Trigger mode is GPU_TIME_INTERVAL (interval is nanoseconds).\n",
        argv0);
}

static int parse(int argc, char** argv, Opt* o) {
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--interval-ns") && i + 1 < argc) o->interval_ns = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) o->seconds = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--hw-buffer") && i + 1 < argc) o->hw_bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--max-samples") && i + 1 < argc) o->max_samples = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--summary")) o->summary = 1;
        else if (!std::strcmp(argv[i], "--output") && i + 1 < argc) o->output = argv[++i];
        else if (!std::strcmp(argv[i], "--metrics") && i + 1 < argc) {
            o->metric_store.clear();
            char* dup = strdup(argv[++i]);
            for (char* p = strtok(dup, ","); p; p = strtok(nullptr, ",")) o->metric_store.push_back(p);
            free(dup);
        } else {
            usage(argv[0]);
            return 1;
        }
    }
    if (o->output.empty() || o->interval_ns == 0 || o->max_samples == 0) {
        usage(argv[0]);
        return 1;
    }
    if (o->metric_store.empty()) {
        o->metric_store.push_back("sm__inst_issued.sum");
        o->metric_store.push_back("sm__cycles_active.sum");
        o->metric_store.push_back("dram__throughput.sum.pct_of_peak_sustained_elapsed");
    }
    o->metrics.resize(o->metric_store.size());
    for (size_t i = 0; i < o->metric_store.size(); ++i) o->metrics[i] = o->metric_store[i].c_str();
    return 0;
}

static std::atomic<int> g_stop{0};
static void on_sig(int) { g_stop.store(1); }

int main(int argc, char** argv) {
    Opt opt;
    if (parse(argc, argv, &opt)) return 2;
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    cudaFree(0);
    CUdevice dev;
    cuDeviceGet(&dev, 0);
    char dname[128] = {0};
    cuDeviceGetName(dname, sizeof dname, dev);

    CUpti_Profiler_Initialize_Params pinit{};
    pinit.structSize = CUpti_Profiler_Initialize_Params_STRUCT_SIZE;
    CUptiResult r = cuptiProfilerInitialize(&pinit);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "profilerInit=%d %s\n", (int)r, cupti_str(r)); return 1; }

    CUpti_Device_GetChipName_Params chip{};
    chip.structSize = CUpti_Device_GetChipName_Params_STRUCT_SIZE;
    chip.deviceIndex = 0;
    r = cuptiDeviceGetChipName(&chip);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "chip=%d %s\n", (int)r, cupti_str(r)); return 1; }

    std::vector<uint8_t> avail;
    int avail_ok = 0;
    CUptiResult avail_err = CUPTI_SUCCESS;
    {
        CUpti_PmSampling_GetCounterAvailability_Params a{};
        a.structSize = CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE;
        a.deviceIndex = 0;
        r = cuptiPmSamplingGetCounterAvailability(&a);
        if (r == CUPTI_SUCCESS && a.counterAvailabilityImageSize) {
            avail.resize(a.counterAvailabilityImageSize);
            a.pCounterAvailabilityImage = avail.data();
            r = cuptiPmSamplingGetCounterAvailability(&a);
        }
        avail_err = r;
        avail_ok = (r == CUPTI_SUCCESS);
        if (!avail_ok) avail.clear();
    }

    CUpti_Profiler_Host_Initialize_Params host{};
    host.structSize = CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE;
    host.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    host.pChipName = chip.pChipName;
    host.pCounterAvailabilityImage = avail_ok ? avail.data() : nullptr;
    r = cuptiProfilerHostInitialize(&host);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "hostInit=%d %s\n", (int)r, cupti_str(r)); return 1; }

    CUpti_Profiler_Host_ConfigAddMetrics_Params add{};
    add.structSize = CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE;
    add.pHostObject = host.pHostObject;
    add.ppMetricNames = opt.metrics.data();
    add.numMetrics = opt.metrics.size();
    r = cuptiProfilerHostConfigAddMetrics(&add);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "addMetrics=%d %s\n", (int)r, cupti_str(r)); return 1; }

    CUpti_Profiler_Host_GetConfigImageSize_Params csz{};
    csz.structSize = CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE;
    csz.pHostObject = host.pHostObject;
    r = cuptiProfilerHostGetConfigImageSize(&csz);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "configSize=%d %s\n", (int)r, cupti_str(r)); return 1; }
    std::vector<uint8_t> config(csz.configImageSize);
    CUpti_Profiler_Host_GetConfigImage_Params cimg{};
    cimg.structSize = CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE;
    cimg.pHostObject = host.pHostObject;
    cimg.configImageSize = config.size();
    cimg.pConfigImage = config.data();
    r = cuptiProfilerHostGetConfigImage(&cimg);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "configImage=%d %s\n", (int)r, cupti_str(r)); return 1; }

    CUpti_Profiler_Host_GetNumOfPasses_Params passes{};
    passes.structSize = CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE;
    passes.pConfigImage = config.data();
    passes.configImageSize = config.size();
    r = cuptiProfilerHostGetNumOfPasses(&passes);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "passes=%d %s\n", (int)r, cupti_str(r)); return 1; }

    FILE* meta = fopen((opt.output + ".meta").c_str(), "w");
    if (!meta) { perror("meta"); return 1; }
    std::fprintf(meta, "device=%s\nchip=%s\n", dname, chip.pChipName ? chip.pChipName : "");
    std::fprintf(meta, "availability=%s err=%d %s bytes=%zu\n",
                 avail_ok ? "filled" : "null_image", (int)avail_err, cupti_str(avail_err), avail.size());
    std::fprintf(meta, "interval_ns=%llu hw_buffer=%zu max_samples=%u num_passes=%zu config_bytes=%zu\n",
                 (unsigned long long)opt.interval_ns, opt.hw_bytes, opt.max_samples,
                 passes.numOfPasses, config.size());
    std::fprintf(meta, "trigger=GPU_TIME_INTERVAL append=KEEP_OLDEST summary=%d\nmetrics=", opt.summary);
    for (size_t i = 0; i < opt.metrics.size(); ++i) std::fprintf(meta, "%s%s", i ? "," : "", opt.metrics[i]);
    std::fprintf(meta, "\n");
    std::fflush(meta);

    if (passes.numOfPasses != 1) {
        std::fprintf(stderr, "numOfPasses=%zu (PM Sampling needs 1)\n", passes.numOfPasses);
        std::fprintf(meta, "setConfig=skipped passes\n");
        fclose(meta);
        return 1;
    }

    CUpti_PmSampling_Enable_Params en{};
    en.structSize = CUpti_PmSampling_Enable_Params_STRUCT_SIZE;
    en.deviceIndex = 0;
    r = cuptiPmSamplingEnable(&en);
    std::fprintf(meta, "enable=%d %s\n", (int)r, cupti_str(r));
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "enable=%d %s\n", (int)r, cupti_str(r)); fclose(meta); return 1; }

    CUpti_PmSampling_SetConfig_Params cfg{};
    cfg.structSize = CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE;
    cfg.pPmSamplingObject = en.pPmSamplingObject;
    cfg.configSize = config.size();
    cfg.pConfig = config.data();
    cfg.hardwareBufferSize = opt.hw_bytes;
    cfg.samplingInterval = opt.interval_ns;
    cfg.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    cfg.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
    r = cuptiPmSamplingSetConfig(&cfg);
    std::fprintf(meta, "setConfig=%d %s\n", (int)r, cupti_str(r));
    std::fflush(meta);
    if (r != CUPTI_SUCCESS) {
        std::fprintf(stderr, "setConfig=%d %s\n", (int)r, cupti_str(r));
        CUpti_PmSampling_Disable_Params dis{};
        dis.structSize = CUpti_PmSampling_Disable_Params_STRUCT_SIZE;
        dis.pPmSamplingObject = en.pPmSamplingObject;
        cuptiPmSamplingDisable(&dis);
        fclose(meta);
        return 1;
    }

    CUpti_PmSampling_GetCounterDataSize_Params dsz{};
    dsz.structSize = CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE;
    dsz.pPmSamplingObject = en.pPmSamplingObject;
    dsz.pMetricNames = opt.metrics.data();
    dsz.numMetrics = opt.metrics.size();
    dsz.maxSamples = opt.max_samples;
    r = cuptiPmSamplingGetCounterDataSize(&dsz);
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "counterSize=%d %s\n", (int)r, cupti_str(r)); return 1; }
    std::vector<uint8_t> image(dsz.counterDataSize);
    auto reset_image = [&]() {
        CUpti_PmSampling_CounterDataImage_Initialize_Params dimg{};
        dimg.structSize = CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE;
        dimg.pPmSamplingObject = en.pPmSamplingObject;
        dimg.counterDataSize = image.size();
        dimg.pCounterData = image.data();
        return cuptiPmSamplingCounterDataImageInitialize(&dimg);
    };
    r = reset_image();
    if (r != CUPTI_SUCCESS) { std::fprintf(stderr, "counterInit=%d %s\n", (int)r, cupti_str(r)); return 1; }
    std::fprintf(meta, "counter_data_bytes=%zu\n", image.size());

    FILE* out = fopen(opt.output.c_str(), "w");
    if (!out) { perror(opt.output.c_str()); return 1; }
    std::fprintf(out, "i,start_ts,end_ts,host_mono_ns,overflow");
    for (size_t i = 0; i < opt.metrics.size(); ++i) std::fprintf(out, ",%s", opt.metrics[i]);
    std::fprintf(out, "\n");

    unsigned long long* d_stamp = nullptr;
    cudaMalloc(&d_stamp, sizeof(unsigned long long));
    unsigned long long host0 = host_mono_ns();
    unsigned long long gt0 = read_stamp(d_stamp);
    std::fprintf(meta, "align0 host_mono_ns=%llu globaltimer=%llu\n", host0, gt0);

    std::atomic<uint64_t> n_samples{0};
    std::atomic<uint64_t> n_overflow{0};
    std::atomic<uint64_t> n_decode{0};
    std::atomic<uint64_t> decode_ns{0};
    struct Span {
        uint64_t n = 0, n_wide = 0, n_wide_rest = 0, n_gap = 0, n_ov = 0;
        double sum_d = 0, sum_d2 = 0;
        uint64_t min_d = ~0ull, max_d = 0, first_d = 0;
        int64_t max_gap = 0;
        uint64_t first_start = 0, last_end = 0, prev_end = 0;
        uint64_t max_host_gap = 0, prev_host = 0;
        int have = 0;
    } span;
    int fail = 0;

    std::thread dec([&]() {
        std::vector<double> vals(opt.metrics.size());
        while (!g_stop.load()) {
            auto t0 = std::chrono::steady_clock::now();
            CUpti_PmSampling_DecodeData_Params decp{};
            decp.structSize = CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE;
            decp.pPmSamplingObject = en.pPmSamplingObject;
            decp.pCounterDataImage = image.data();
            decp.counterDataImageSize = image.size();
            CUptiResult dr = cuptiPmSamplingDecodeData(&decp);
            n_decode.fetch_add(1);
            if (dr != CUPTI_SUCCESS) {
                std::fprintf(stderr, "decode=%d %s overflow=%u reason=%d\n",
                             (int)dr, cupti_str(dr), decp.overflow, (int)decp.decodeStopReason);
                fail = 1;
                g_stop.store(1);
                return;
            }
            if (decp.overflow) n_overflow.fetch_add(1);
            CUpti_PmSampling_GetCounterDataInfo_Params info{};
            info.structSize = CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE;
            info.pCounterDataImage = image.data();
            info.counterDataImageSize = image.size();
            if (cuptiPmSamplingGetCounterDataInfo(&info) != CUPTI_SUCCESS) continue;
            for (size_t i = 0; i < info.numCompletedSamples; ++i) {
                CUpti_PmSampling_CounterData_GetSampleInfo_Params si{};
                si.structSize = CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE;
                si.pPmSamplingObject = en.pPmSamplingObject;
                si.pCounterDataImage = image.data();
                si.counterDataImageSize = image.size();
                si.sampleIndex = i;
                if (cuptiPmSamplingCounterDataGetSampleInfo(&si) != CUPTI_SUCCESS) continue;
                CUpti_Profiler_Host_EvaluateToGpuValues_Params ev{};
                ev.structSize = CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE;
                ev.pHostObject = host.pHostObject;
                ev.pCounterDataImage = image.data();
                ev.counterDataImageSize = image.size();
                ev.rangeIndex = i;
                ev.ppMetricNames = opt.metrics.data();
                ev.numMetrics = opt.metrics.size();
                ev.pMetricValues = vals.data();
                if (cuptiProfilerHostEvaluateToGpuValues(&ev) != CUPTI_SUCCESS) continue;
                unsigned long long now = host_mono_ns();
                uint64_t idx = n_samples.fetch_add(1);
                uint64_t dur = si.endTimestamp - si.startTimestamp;
                if (!span.have) {
                    span.first_start = si.startTimestamp;
                    span.first_d = dur;
                    span.have = 1;
                } else if (si.startTimestamp != span.prev_end) {
                    int64_t gap = (int64_t)si.startTimestamp - (int64_t)span.prev_end;
                    span.n_gap++;
                    if (gap > span.max_gap) span.max_gap = gap;
                }
                span.prev_end = si.endTimestamp;
                span.last_end = si.endTimestamp;
                span.n++;
                span.sum_d += (double)dur;
                span.sum_d2 += (double)dur * (double)dur;
                if (dur < span.min_d) span.min_d = dur;
                if (dur > span.max_d) span.max_d = dur;
                if (dur > opt.interval_ns + opt.interval_ns / 5) {
                    span.n_wide++;
                    if (idx > 0) span.n_wide_rest++;
                }
                if (decp.overflow) span.n_ov++;
                if (span.prev_host && now - span.prev_host > span.max_host_gap)
                    span.max_host_gap = now - span.prev_host;
                span.prev_host = now;
                if (!opt.summary) {
                    std::fprintf(out, "%llu,%llu,%llu,%llu,%u",
                                 (unsigned long long)idx,
                                 (unsigned long long)si.startTimestamp,
                                 (unsigned long long)si.endTimestamp,
                                 now, decp.overflow);
                    for (double v : vals) std::fprintf(out, ",%.9g", v);
                    std::fprintf(out, "\n");
                }
            }
            if (!opt.summary && info.numCompletedSamples) std::fflush(out);
            reset_image();
            decode_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        }
    });

    CUpti_PmSampling_Start_Params st{};
    st.structSize = CUpti_PmSampling_Start_Params_STRUCT_SIZE;
    st.pPmSamplingObject = en.pPmSamplingObject;
    r = cuptiPmSamplingStart(&st);
    std::fprintf(meta, "start=%d %s\n", (int)r, cupti_str(r));
    std::fflush(meta);
    if (r != CUPTI_SUCCESS) {
        std::fprintf(stderr, "start=%d %s\n", (int)r, cupti_str(r));
        g_stop.store(1);
        dec.join();
        fail = 1;
    } else {
        std::fprintf(stderr, "sampling\n");
        std::fflush(stderr);
        unsigned long long t_end = host_mono_ns() + (unsigned long long)(opt.seconds * 1e9);
        int mid = 0;
        if (opt.seconds <= 0) t_end = ~0ull;
        while (!g_stop.load()) {
            unsigned long long now = host_mono_ns();
            if (opt.seconds > 0 && now >= t_end) break;
            if (!mid && opt.seconds > 0 && now >= host0 + (unsigned long long)(opt.seconds * 0.5e9)) {
                unsigned long long h = host_mono_ns();
                unsigned long long g = read_stamp(d_stamp);
                std::fprintf(meta, "align_mid host_mono_ns=%llu globaltimer=%llu\n", h, g);
                mid = 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        CUpti_PmSampling_Stop_Params sp{};
        sp.structSize = CUpti_PmSampling_Stop_Params_STRUCT_SIZE;
        sp.pPmSamplingObject = en.pPmSamplingObject;
        r = cuptiPmSamplingStop(&sp);
        std::fprintf(meta, "stop=%d %s\n", (int)r, cupti_str(r));
        g_stop.store(1);
        dec.join();
        unsigned long long h1 = host_mono_ns();
        unsigned long long g1 = read_stamp(d_stamp);
        std::fprintf(meta, "align1 host_mono_ns=%llu globaltimer=%llu\n", h1, g1);
    }

    std::fprintf(meta, "samples=%llu overflow_decodes=%llu decode_calls=%llu decode_cpu_ns=%llu\n",
                 (unsigned long long)n_samples.load(),
                 (unsigned long long)n_overflow.load(),
                 (unsigned long long)n_decode.load(),
                 (unsigned long long)decode_ns.load());
    if (span.n) {
        double mean = span.sum_d / (double)span.n;
        double var = span.sum_d2 / (double)span.n - mean * mean;
        if (var < 0) var = 0;
        std::fprintf(meta,
            "span_samples=%llu dur_mean_ns=%.3f dur_sd_ns=%.3f dur_min_ns=%llu dur_max_ns=%llu\n"
            "first_dur_ns=%llu wide_intervals=%llu wide_after_first=%llu timestamp_gaps=%llu max_gap_ns=%lld\n"
            "overflow_samples=%llu first_start=%llu last_end=%llu max_host_gap_ns=%llu\n",
            (unsigned long long)span.n, mean, std::sqrt(var),
            (unsigned long long)span.min_d, (unsigned long long)span.max_d,
            (unsigned long long)span.first_d,
            (unsigned long long)span.n_wide, (unsigned long long)span.n_wide_rest,
            (unsigned long long)span.n_gap, (long long)span.max_gap,
            (unsigned long long)span.n_ov,
            (unsigned long long)span.first_start, (unsigned long long)span.last_end,
            (unsigned long long)span.max_host_gap);
    }
    fclose(out);
    fclose(meta);

    CUpti_PmSampling_Disable_Params dis{};
    dis.structSize = CUpti_PmSampling_Disable_Params_STRUCT_SIZE;
    dis.pPmSamplingObject = en.pPmSamplingObject;
    cuptiPmSamplingDisable(&dis);
    CUpti_Profiler_Host_Deinitialize_Params de{};
    de.structSize = CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE;
    de.pHostObject = host.pHostObject;
    cuptiProfilerHostDeinitialize(&de);
    CUpti_Profiler_DeInitialize_Params dend{};
    dend.structSize = CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE;
    cuptiProfilerDeInitialize(&dend);
    cudaFree(d_stamp);
    return fail ? 1 : 0;
}
