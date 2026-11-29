/* Host-only plant for the eighteenth pass.
 * Links gputronic_law.o. Forms Z, calls the law hook, then clamps the
 * SM count onto [2, 82]. Does not reimplement the PI, the Kalman filter,
 * the rate window, the EMA, or the fit table, and does not call gold.cu.
 *
 * The count-to-rate map is the conf-a1 probe table plus full width.
 * Scale changes rounds the way gold_scaled_rounds does, and the pulse
 * rate is taken to move as 512/rounds. A first-order lag of 0.048 s is
 * the open-loop autocorrelation lag of the 49-million closing base, used
 * here as a time constant. That lag is a peak, not an exponential, so
 * this is a stand-in, not a fit to the closed-loop scores. */
#include "gputronic_law.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define SIM_SEED 20261129ull
#define SIM_DT 10e-6f
#define SIM_LAG_S 0.048
#define SIM_NOISE_S 0.048
#define SIM_NOISE_SD 0.01761
#define SIM_NOISE_GAIN 1.0
#define SIM_N 82
#define SIM_FLOOR 2
#define SIM_Z_CEIL 10.0f
#define SIM_Z_FLOOR 0.3f
#define SIM_BASE_ROUNDS 512

/* conf-a1 [CAL], logs/2026-10-18_fifteenth-pass/conf-a1.txt.
 * Full width is that launch's rate_ref. The four probes follow. */
static const int k_probe_n[] = {61, 41, 20, 2};
static const double k_probe_rate[] = {36999829.0, 24761097.8, 12226696.6, 1225116.4};
static const double k_rate_ref = 49561284.0;
static const int k_map_n[] = {82, 61, 41, 20, 2};
static const double k_map_rate[] = {49561284.0, 36999829.0, 24761097.8, 12226696.6, 1225116.4};

/* conf-a1 1 ms trace, t_ms in [15000, 45000), z_hat. Population SD. */
static const double k_load_sd = 0.0372;

static FILE* g_sum;
static uint64_t g_rng;

static void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    if (g_sum) {
        va_start(ap, fmt);
        vfprintf(g_sum, fmt, ap);
        va_end(ap);
    }
}

static uint64_t xorshift(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x ? x : 0x9e3779b97f4a7c15ull;
    return g_rng;
}

static double urand(void) {
    return (double)(xorshift() >> 11) * (1.0 / 9007199254740992.0);
}

static double gauss(void) {
    double u1 = urand();
    double u2 = urand();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.141592653589793 * u2);
}

static uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void mix(unsigned long long* c, unsigned v) {
    *c ^= (unsigned long long)v + 0x9e3779b97f4a7c15ull + (*c << 6) + (*c >> 2);
}

static int rounds_of(int milli) {
    if (milli < 1) milli = 1;
    int r = (int)(((unsigned long long)SIM_BASE_ROUNDS * (unsigned)milli + 500ull) / 1000ull);
    if (r < 1) r = 1;
    if (r > 4096) r = 4096;
    return r;
}

static double rate_at_n(int n) {
    if (n >= k_map_n[0]) return k_map_rate[0];
    if (n <= k_map_n[4]) return k_map_rate[4];
    for (int i = 0; i < 4; i++) {
        int n0 = k_map_n[i];
        int n1 = k_map_n[i + 1];
        if (n <= n0 && n >= n1) {
            double frac = (double)(n0 - n) / (double)(n0 - n1);
            return k_map_rate[i] + frac * (k_map_rate[i + 1] - k_map_rate[i]);
        }
    }
    return k_map_rate[0];
}

static double rate_ss(int n, int milli) {
    return rate_at_n(n) * ((double)SIM_BASE_ROUNDS / (double)rounds_of(milli));
}

static int in_band(float z, float target) {
    double err = fabs((double)z - (double)target);
    double rounded = round(err * 1e5) / 1e5;
    return rounded <= 0.08;
}

static float clampf(float z) {
    if (z > SIM_Z_CEIL) return SIM_Z_CEIL;
    if (z < SIM_Z_FLOOR) return SIM_Z_FLOOR;
    return z;
}

static int median_of(const int* hist, unsigned long long n) {
    if (n == 0) return -1;
    unsigned long long half = n / 2;
    unsigned long long acc = 0;
    for (int i = 0; i <= SIM_N; i++) {
        acc += (unsigned long long)hist[i];
        if (acc > half) return i;
    }
    return SIM_N;
}

static int distinct_of(const int* hist) {
    int d = 0;
    for (int i = 0; i <= SIM_N; i++)
        if (hist[i]) d++;
    return d;
}

typedef struct {
    const char* name;
    double t0, t1;
    unsigned long long nms, inb, l10, l10in;
    unsigned long long moves0, rail0, pit0;
    unsigned long long moves, rail, pit;
    double zsum, z2;
    float zmin, zmax;
    double last_out;
    int end_in, begun, end_n, nmin, nmax;
    int hist[SIM_N + 1];
} Hold;

typedef struct {
    unsigned long long nms;
    double rate_sum, persm_sum;
    int hist[SIM_N + 1];
} Bin;

typedef struct {
    unsigned long long checksum;
    float n_ff, spu, iclamp;
    Hold hold[4];
    Bin up[4], down[4];
    int end_n;
    float end_i;
    int win_ticks;
    int have_dead;
    double first_ms, half_ms;
    double whole_mean, whole_sd;
    unsigned long long whole_n, whole_inb, whole_moves;
    float whole_zmin, whole_zmax;
} RunOut;

static void hold_begin(Hold* h, const char* name, double t0, double t1,
                       const GPUtronicLawPi* pi) {
    memset(h, 0, sizeof *h);
    h->name = name;
    h->t0 = t0;
    h->t1 = t1;
    h->zmin = 1e30f;
    h->zmax = -1e30f;
    h->last_out = -1.0;
    h->nmin = 999;
    h->nmax = -1;
    h->end_n = -1;
    h->moves0 = pi->st_moves;
    h->rail0 = pi->st_rail;
    h->pit0 = pi->st_ticks;
    h->begun = 1;
}

static void hold_sample(Hold* h, double t, float z, int n, float target) {
    h->nms++;
    h->zsum += (double)z;
    h->z2 += (double)z * (double)z;
    if (z < h->zmin) h->zmin = z;
    if (z > h->zmax) h->zmax = z;
    if (n < h->nmin) h->nmin = n;
    if (n > h->nmax) h->nmax = n;
    h->end_n = n;
    if (n >= 0 && n <= SIM_N) h->hist[n]++;
    if (in_band(z, target)) {
        h->inb++;
        h->end_in = 1;
    } else {
        h->end_in = 0;
        h->last_out = t;
    }
    if (t >= h->t1 - 10.0) {
        h->l10++;
        if (in_band(z, target)) h->l10in++;
    }
}

static void hold_close(Hold* h, const GPUtronicLawPi* pi) {
    if (!h->begun) return;
    h->moves = pi->st_moves - h->moves0;
    h->rail = pi->st_rail - h->rail0;
    h->pit = pi->st_ticks - h->pit0;
}

static void bin_sample(Bin* b, int n, float rate) {
    b->nms++;
    b->rate_sum += (double)rate;
    if (n > 0) b->persm_sum += (double)rate / (double)n;
    if (n >= 0 && n <= SIM_N) b->hist[n]++;
}

static int bin_of(int milli) {
    if (milli >= 800 && milli < 825) return 0;
    if (milli >= 1000 && milli < 1025) return 1;
    if (milli >= 1175 && milli < 1200) return 2;
    if (milli == 1200) return 3;
    return -1;
}

/* ramp60-cl.sched: 10 s at scale 1, then milli 800..1200 in 150 ms steps,
 * 1200 held one step, then 1199..801, then 10 s at scale 1. The host keeps
 * the last point until the next one. 800 is not held again on the way down. */
static int ramp_milli(double t) {
    double ms = t * 1000.0;
    if (ms < 10000.0 || ms >= 130000.0) return 1000;
    int i = (int)floor((ms - 10000.0) / 150.0);
    if (i < 0) i = 0;
    if (i <= 400) return 800 + i;
    if (i >= 800) return 1000;
    return 1600 - i;
}

static void protocol(double t, int ramp, int* phase, int* milli, double* t0, double* t1) {
    if (!ramp) {
        if (t < 15.0) {
            *phase = 0; *milli = 1000; *t0 = 0.0; *t1 = 15.0;
        } else if (t < 45.0) {
            *phase = 1; *milli = 1200; *t0 = 15.0; *t1 = 45.0;
        } else {
            *phase = 2; *milli = 1000; *t0 = 45.0; *t1 = 75.0;
        }
        return;
    }
    double ms = t * 1000.0;
    *milli = ramp_milli(t);
    if (ms < 10000.0) {
        *phase = 0; *t0 = 0.0; *t1 = 10.0;
    } else if (ms < 70150.0) {
        *phase = 1; *t0 = 10.0; *t1 = 70.15;
    } else if (ms < 130000.0) {
        *phase = 2; *t0 = 70.15; *t1 = 130.0;
    } else {
        *phase = 3; *t0 = 130.0; *t1 = 140.0;
    }
}

static const char* k_load_name[] = {"pre", "load", "return", ""};
static const char* k_ramp_name[] = {"open", "up", "down", "close"};
static const char* k_phase_csv[] = {"pre", "load", "return", "close"};
static const char* k_ramp_csv[] = {"open", "up", "down", "close"};

typedef struct {
    double dt_d, lag_a, phi, sigma;
} StepC;

static StepC step_coeffs(void) {
    StepC c;
    c.dt_d = (double)SIM_DT;
    c.lag_a = 1.0 - exp(-c.dt_d / SIM_LAG_S);
    c.phi = exp(-c.dt_d / SIM_NOISE_S);
    double sd = SIM_NOISE_SD * SIM_NOISE_GAIN;
    c.sigma = sd * sqrt(1.0 - c.phi * c.phi);
    return c;
}

typedef struct {
    double t;
    float z;
} WinZ;

static void fit_case(float target, int override, float* n_ff, float* spu, float* iclamp) {
    GPUtronicLawFit f;
    memset(&f, 0, sizeof f);
    f.num_sm = SIM_N;
    f.target_z = target;
    f.n_probe = 4;
    f.probe_n = k_probe_n;
    f.rates = k_probe_rate;
    f.rate_ref = k_rate_ref;
    f.label = "cuda";
    gputronic_law_fit_table(&f);
    *n_ff = f.n_ff;
    *spu = f.sms_per_u;
    *iclamp = gputronic_law_iclamp(0.08f, f.sms_per_u, SIM_N, 0.0f, override, 15.0f);
}

static int run_case(const char* name, float target, int override, int ramp,
                    const char* csv_path, float n_ff, float spu, float iclamp,
                    RunOut* out) {
    memset(out, 0, sizeof *out);
    out->n_ff = n_ff;
    out->spu = spu;
    out->iclamp = iclamp;
    out->whole_zmin = 1e30f;
    out->whole_zmax = -1e30f;

    g_rng = SIM_SEED;
    StepC c = step_coeffs();
    double dur = ramp ? 140.0 : 75.0;
    unsigned long ntick = (unsigned long)floor(dur / c.dt_d + 0.5);
    float rate_ref = (float)k_rate_ref;

    GPUtronicLawVtable hook = gputronic_law_vtable_current();
    GPUtronicLawPi pi;
    memset(&pi, 0, sizeof pi);
    pi.target_z = target;
    pi.kp = 0.55f;
    pi.ki = 0.08f;
    pi.kd = 0.0f;
    pi.deadband = 0.08f;
    pi.n_ff = n_ff;
    pi.sms_per_u = spu;
    pi.iclamp = iclamp;
    pi.num_sm = SIM_N;
    pi.sm_floor = SIM_FLOOR;

    GPUtronicLawKalman k;
    memset(&k, 0, sizeof k);
    k.z_hat = 1.0f;
    k.P[0][0] = 1.0f;
    k.P[1][1] = 1.0f;

    GPUtronicLawRate rate;
    memset(&rate, 0, sizeof rate);
    rate.win_s = 0.008;

    int n = (int)floorf(n_ff + 0.5f);
    if (n < SIM_FLOOR) n = SIM_FLOOR;
    if (n > SIM_N) n = SIM_N;
    pi.held_sms = n;

    /* Both protocols open at scale 1. confirm.sched and ramp60-cl.sched. */
    double plant = rate_ss(n, 1000);
    double noise = 0.0;
    double acc = 0.0;

    FILE* csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) {
            fprintf(stderr, "cannot write %s: %s\n", csv_path, strerror(errno));
            return -1;
        }
        fprintf(csv, "time_s,scale,z_raw,z_hat,active_sms,rate_ema,integral,phase\n");
    }

    WinZ* wz = NULL;
    unsigned wz_n = 0, wz_cap = 0;
    if (!ramp) {
        wz_cap = 12000;
        wz = calloc(wz_cap, sizeof *wz);
        if (!wz) {
            if (csv) fclose(csv);
            return -1;
        }
    }

    int phase = -1;
    int win_seen = 0;

    for (unsigned long tick = 0; tick < ntick; tick++) {
        double t = (double)tick * c.dt_d;
        int ph, milli;
        double t0, t1;
        protocol(t, ramp, &ph, &milli, &t0, &t1);
        if (ph != phase) {
            if (phase >= 0) hold_close(&out->hold[phase], &pi);
            phase = ph;
            const char* hn = ramp ? k_ramp_name[ph] : k_load_name[ph];
            hold_begin(&out->hold[ph], hn, t0, t1, &pi);
        }

        double frac = 1.0 + noise;
        if (frac < 0.05) frac = 0.05;
        double ss = rate_ss(n, milli);
        plant += (ss - plant) * c.lag_a;
        double observed = plant * frac;
        if (observed < 1.0) observed = 1.0;
        acc += observed * c.dt_d;
        unsigned long long dpulse = (unsigned long long)acc;
        acc -= (double)dpulse;
        noise = c.phi * noise + c.sigma * gauss();

        int closed = gputronic_law_rate_tick(&rate, SIM_DT, dpulse, 0);
        float z_raw;
        if (rate.rate_ema <= 1.0f) z_raw = k.z_hat;
        else z_raw = rate_ref / (rate.rate_ema + 1.0f);
        z_raw = clampf(z_raw);
        gputronic_law_kalman_update(&k, z_raw, SIM_DT);
        float z = clampf(k.z_hat);

        pi.z = z;
        pi.dzdt_hat = k.dzdt_hat;
        pi.held_sms = n;
        hook.pi_tick(&pi, SIM_DT);
        int n_cmd = pi.n_cmd;
        if (n_cmd < SIM_FLOOR) n_cmd = SIM_FLOOR;
        if (n_cmd > SIM_N) n_cmd = SIM_N;
        n = n_cmd;
        pi.held_sms = n;

        if (closed) {
            if (!win_seen) {
                out->win_ticks = (int)tick + 1;
                win_seen = 1;
            }
            if (csv) {
                const char* pn = ramp ? k_ramp_csv[ph] : k_phase_csv[ph];
                fprintf(csv, "%.5f,%.3f,%.5f,%.5f,%d,%.1f,%.5f,%s\n",
                        t, milli / 1000.0, z_raw, z, n, rate.rate_ema, pi.integral, pn);
            }
            mix(&out->checksum, (unsigned)n);
            mix(&out->checksum, fbits(z));
            mix(&out->checksum, fbits(pi.integral));
            if (wz && wz_n < wz_cap) {
                wz[wz_n].t = t;
                wz[wz_n].z = z_raw;
                wz_n++;
            }
        }

        if ((tick % 100ull) == 99ull) {
            hold_sample(&out->hold[ph], t, z, n, target);
            out->whole_n++;
            out->whole_mean += (double)z; /* sum, divide later */
            out->whole_sd += (double)z * (double)z;
            if (z < out->whole_zmin) out->whole_zmin = z;
            if (z > out->whole_zmax) out->whole_zmax = z;
            if (in_band(z, target)) out->whole_inb++;
            if (ramp && (ph == 1 || ph == 2)) {
                int b = bin_of(milli);
                if (b >= 0) bin_sample(ph == 1 ? &out->up[b] : &out->down[b], n, rate.rate_ema);
            }
        }
    }
    if (phase >= 0) hold_close(&out->hold[phase], &pi);
    out->end_n = n;
    out->end_i = pi.integral;
    out->whole_moves = pi.st_moves;
    if (out->whole_n) {
        double mean = out->whole_mean / (double)out->whole_n;
        double var = out->whole_sd / (double)out->whole_n - mean * mean;
        out->whole_sd = var > 0.0 ? sqrt(var) : 0.0;
        out->whole_mean = mean;
    }

    if (!ramp && wz_n > 2) {
        float z0 = wz[0].z;
        unsigned i0 = 0;
        for (unsigned i = 0; i < wz_n; i++) {
            if (wz[i].t < 15.0) {
                z0 = wz[i].z;
                i0 = i;
            }
        }
        int found = 0;
        unsigned ifr = 0;
        for (unsigned i = i0; i < wz_n; i++) {
            if (wz[i].t >= 15.0 && fabsf(wz[i].z - z0) >= 5e-6f) {
                found = 1;
                ifr = i;
                break;
            }
        }
        if (found) {
            /* The load raises Z. A downward 5e-6 blip is window noise.
             * The first rise is the comparable mark. */
            int rose = 0;
            for (unsigned i = i0; i < wz_n; i++) {
                if (wz[i].t >= 15.0 && wz[i].z > z0 + 5e-6f) {
                    ifr = i;
                    rose = 1;
                    break;
                }
            }
            if (!rose) found = 0;
        }
        if (found) {
            out->have_dead = 1;
            out->first_ms = (wz[ifr].t - 15.0) * 1000.0;
            float zf = wz[ifr].z;
            float extreme = zf;
            double tlim = wz[ifr].t + 0.080;
            for (unsigned i = ifr; i < wz_n && wz[i].t <= tlim; i++) {
                if (wz[i].z > extreme) extreme = wz[i].z;
            }
            float half = zf + 0.5f * (extreme - zf);
            out->half_ms = -1.0;
            for (unsigned i = ifr; i < wz_n && wz[i].t <= tlim; i++) {
                if (wz[i].z >= half) {
                    out->half_ms = (wz[i].t - 15.0) * 1000.0;
                    break;
                }
            }
        }
    }

    free(wz);
    if (csv) fclose(csv);
    (void)name;
    (void)override;
    return 0;
}

static void print_hold(const Hold* h, float target) {
    if (!h->begun || h->nms == 0) {
        say("  %s: no samples\n", h->name ? h->name : "?");
        return;
    }
    double mean = h->zsum / (double)h->nms;
    double var = h->z2 / (double)h->nms - mean * mean;
    double sd = var > 0.0 ? sqrt(var) : 0.0;
    double share = 100.0 * (double)h->inb / (double)h->nms;
    double l10 = h->l10 ? 100.0 * (double)h->l10in / (double)h->l10 : 0.0;
    double rail = h->pit ? 100.0 * (double)h->rail / (double)h->pit : 0.0;
    int med = median_of(h->hist, h->nms);
    say("  %s: in_band=%.1f%% last10=%.1f%% samples=%llu moves=%llu "
        "z_mean=%.4f z_sd=%.4f z=[%.4f, %.4f] overshoot=%.4f "
        "n=%d..%d med=%d end=%d distinct=%d rail=%.2f%%",
        h->name, share, l10, h->nms, h->moves, mean, sd, h->zmin, h->zmax,
        h->zmax - target, h->nmin, h->nmax, med, h->end_n, distinct_of(h->hist), rail);
    if (h->end_in && h->last_out < 0.0) say(" settle=0.000s\n");
    else if (h->end_in) say(" settle=%.3fs\n", h->last_out - h->t0);
    else say(" settle=none\n");
}

static void print_bins(const char* leg, const Bin* b) {
    static const char* lab[] = {"0.800-0.824", "1.000-1.024", "1.175-1.199", "1.200"};
    for (int i = 0; i < 4; i++) {
        if (!b[i].nms) {
            say("  %s %s: no samples\n", leg, lab[i]);
            continue;
        }
        int med = median_of(b[i].hist, b[i].nms);
        say("  %s %s: n=%llu med_n=%d mean_rate=%.0f mean_per_sm=%.0f\n",
            leg, lab[i], b[i].nms, med, b[i].rate_sum / (double)b[i].nms,
            b[i].persm_sum / (double)b[i].nms);
    }
}

static void print_run(const char* name, int ramp, float target, int override, const RunOut* r) {
    double budget = (double)r->iclamp * 0.08 * (double)r->spu;
    say("[RUN] %s seed=%llu target=%.2f override=%s n_ff=%.2f sms_per_u=%.2f "
        "iclamp=%.4f budget_sms=%.2f end_n=%d integral=%.4f checksum=%016llx\n",
        name, (unsigned long long)SIM_SEED, target, override ? "15" : "compiled",
        r->n_ff, r->spu, r->iclamp, budget, r->end_n, r->end_i, r->checksum);
    say("  window_ticks=%d dt=%.9g whole in_band=%.1f%% z_mean=%.4f z_sd=%.4f "
        "z=[%.4f, %.4f] moves=%llu samples=%llu\n",
        r->win_ticks, (double)SIM_DT,
        r->whole_n ? 100.0 * (double)r->whole_inb / (double)r->whole_n : 0.0,
        r->whole_mean, r->whole_sd, r->whole_zmin, r->whole_zmax,
        r->whole_moves, r->whole_n);
    int nh = ramp ? 4 : 3;
    for (int i = 0; i < nh; i++) print_hold(&r->hold[i], target);
    if (!ramp) {
        if (r->have_dead && r->half_ms >= 0.0)
            say("  load step: first_z_change=%.2f ms half_change=%.2f ms\n",
                r->first_ms, r->half_ms);
        else if (r->have_dead)
            say("  load step: first_z_change=%.2f ms half_change=none\n", r->first_ms);
        else
            say("  load step: first_z_change=none\n");
    } else {
        print_bins("up", r->up);
        print_bins("down", r->down);
        const Hold* op = &r->hold[0];
        const Hold* cl = &r->hold[3];
        say("  brackets: open med_n=%d per-hold end=%d; close med_n=%d end=%d\n",
            median_of(op->hist, op->nms), op->end_n,
            median_of(cl->hist, cl->nms), cl->end_n);
    }
}

static int judge_primary(const RunOut* r) {
    const Hold* h = &r->hold[1];
    if (!h->begun || !h->nms) {
        say("[CHECK] primary load has no samples\n");
        return -1;
    }
    double share = 100.0 * (double)h->inb / (double)h->nms;
    double sd = 0.0;
    double mean = h->zsum / (double)h->nms;
    double var = h->z2 / (double)h->nms - mean * mean;
    if (var > 0.0) sd = sqrt(var);
    int share_core = share >= 36.0 && share <= 48.0;
    int share_wide = share >= 26.0 && share <= 58.0;
    double moves = (double)h->moves;
    int move_core = moves >= 467.0 && moves <= 621.0;
    int move_wide = moves >= 467.0 * 0.70 && moves <= 621.0 * 1.30;
    int sd_ok = fabs(sd - k_load_sd) <= 0.03;
    say("[CHECK] load in_band=%.1f%% core 36-48 %s; within 10 points (26-58) %s\n",
        share, share_core ? "MET" : "MISS", share_wide ? "MET" : "MISS");
    say("[CHECK] load moves=%llu core 467-621 %s; within 30%% (327-807) %s\n",
        h->moves, move_core ? "MET" : "MISS", move_wide ? "MET" : "MISS");
    say("[CHECK] load z_sd=%.4f vs conf-a1 load-window %.4f (tol 0.03) %s\n",
        sd, k_load_sd, sd_ok ? "MET" : "MISS");
    say("[CHECK] comparison uses 1 ms z_hat samples and the law move counter. "
        "A miss is left as the result.\n");
    return 0;
}

static int finite_run(const RunOut* r) {
    if (r->end_n < SIM_FLOOR || r->end_n > SIM_N) return 0;
    if (!isfinite(r->end_i) || !isfinite(r->whole_mean)) return 0;
    return 1;
}

static void open_probe(void) {
    StepC c = step_coeffs();
    float rate_ref = (float)k_rate_ref;
    int counts[] = {82, 56};
    for (int ci = 0; ci < 2; ci++) {
        int n = counts[ci];
        g_rng = SIM_SEED;
        GPUtronicLawRate rate;
        memset(&rate, 0, sizeof rate);
        rate.win_s = 0.008;
        double plant = rate_ss(n, 1000);
        double noise = 0.0;
        double acc = 0.0;
        double sum = 0.0, sum2 = 0.0;
        unsigned long ns = 0;
        unsigned long ntick = (unsigned long)floor(16.0 / c.dt_d + 0.5);
        for (unsigned long tick = 0; tick < ntick; tick++) {
            double t = (double)tick * c.dt_d;
            double frac = 1.0 + noise;
            if (frac < 0.05) frac = 0.05;
            double observed = plant * frac;
            if (observed < 1.0) observed = 1.0;
            acc += observed * c.dt_d;
            unsigned long long dpulse = (unsigned long long)acc;
            acc -= (double)dpulse;
            noise = c.phi * noise + c.sigma * gauss();
            int closed = gputronic_law_rate_tick(&rate, SIM_DT, dpulse, 0);
            if (!closed || t < 2.0 || rate.rate_ema <= 1.0f) continue;
            float z = clampf(rate_ref / (rate.rate_ema + 1.0f));
            sum += (double)z;
            sum2 += (double)z * (double)z;
            ns++;
        }
        double mean = ns ? sum / (double)ns : 0.0;
        double var = ns ? sum2 / (double)ns - mean * mean : 0.0;
        double sd = var > 0.0 ? sqrt(var) : 0.0;
        say("[OPEN] fixed n=%d scale=1.0 seed=%llu noise_sd=%.5f gain=%.3f "
            "z_raw_mean=%.4f z_raw_sd=%.5f samples=%lu (ceil-hold cites 0.01761 at n=82)\n",
            n, (unsigned long long)SIM_SEED, SIM_NOISE_SD, SIM_NOISE_GAIN, mean, sd, ns);
    }
}

static int ensure_dir(const char* d) {
    if (mkdir(d, 0755) == 0 || errno == EEXIST) return 0;
    fprintf(stderr, "mkdir %s: %s\n", d, strerror(errno));
    return -1;
}

int main(int argc, char** argv) {
    int check = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--check") == 0) check = 1;
        else {
            fprintf(stderr, "usage: gputronic_sim [--check]\n");
            return 2;
        }
    }

    float n_ff_15, spu_15, ic_15, ic_c;
    float n_ff_1, spu_1, ic_1;
    fit_case(1.5f, 1, &n_ff_15, &spu_15, &ic_15);
    ic_c = gputronic_law_iclamp(0.08f, spu_15, SIM_N, 0.0f, 0, 0.0f);
    fit_case(1.0f, 0, &n_ff_1, &spu_1, &ic_1);

    if (!check) {
        if (ensure_dir("results") || ensure_dir("docs") || ensure_dir("docs/analysis")) return 1;
        g_sum = fopen("results/gputronic_sim_summary.txt", "w");
        if (!g_sum) {
            perror("results/gputronic_sim_summary.txt");
            return 1;
        }
    }

    say("gputronic_sim eighteenth pass. seed=%llu dt=%g lag=%g s noise_corr=%g s "
        "noise_sd=%g gain=%g. CSV is one row per rate-window close.\n",
        (unsigned long long)SIM_SEED, (double)SIM_DT, SIM_LAG_S, SIM_NOISE_S,
        SIM_NOISE_SD, SIM_NOISE_GAIN);
    open_probe();

    RunOut primary, again, clamp, z1, primary_ramp, clamp_ramp;
    if (check) {
        if (run_case("primary-load", 1.5f, 1, 0, NULL, n_ff_15, spu_15, ic_15, &primary)) return 1;
        if (run_case("primary-load", 1.5f, 1, 0, NULL, n_ff_15, spu_15, ic_15, &again)) return 1;
        if (primary.checksum != again.checksum || primary.checksum == 0) {
            say("[CHECK] checksum mismatch %016llx vs %016llx\n",
                primary.checksum, again.checksum);
            say("sim-check FAIL\n");
            return 1;
        }
        say("[CHECK] primary load checksum %016llx match\n", primary.checksum);
        print_run("primary-load", 0, 1.5f, 1, &primary);
        if (judge_primary(&primary)) return 1;
        if (run_case("clamp-load", 1.5f, 0, 0, NULL, n_ff_15, spu_15, ic_c, &clamp)) return 1;
        if (run_case("z1-load", 1.0f, 0, 0, NULL, n_ff_1, spu_1, ic_1, &z1)) return 1;
        print_run("clamp-load", 0, 1.5f, 0, &clamp);
        print_run("z1-load", 0, 1.0f, 0, &z1);
        if (!finite_run(&clamp) || !finite_run(&z1) || !finite_run(&primary)) {
            say("sim-check FAIL non-finite\n");
            return 1;
        }
        say("sim-check complete\n");
        return 0;
    }

    struct {
        const char* name;
        float target;
        int override;
        int ramp;
        const char* csv;
        float n_ff, spu, iclamp;
        RunOut* out;
    } cases[] = {
        {"primary-load", 1.5f, 1, 0,
         "docs/analysis/eighteenth-pass-2026-11-29-primary-load.csv",
         n_ff_15, spu_15, ic_15, &primary},
        {"primary-ramp", 1.5f, 1, 1,
         "docs/analysis/eighteenth-pass-2026-11-29-primary-ramp.csv",
         n_ff_15, spu_15, ic_15, &primary_ramp},
        {"clamp-load", 1.5f, 0, 0,
         "docs/analysis/eighteenth-pass-2026-11-29-clamp-load.csv",
         n_ff_15, spu_15, ic_c, &clamp},
        {"clamp-ramp", 1.5f, 0, 1,
         "docs/analysis/eighteenth-pass-2026-11-29-clamp-ramp.csv",
         n_ff_15, spu_15, ic_c, &clamp_ramp},
        {"z1-load", 1.0f, 0, 0,
         "docs/analysis/eighteenth-pass-2026-11-29-z1-load.csv",
         n_ff_1, spu_1, ic_1, &z1},
    };
    for (unsigned i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        if (run_case(cases[i].name, cases[i].target, cases[i].override, cases[i].ramp,
                     cases[i].csv, cases[i].n_ff, cases[i].spu, cases[i].iclamp,
                     cases[i].out)) {
            if (g_sum) fclose(g_sum);
            return 1;
        }
        print_run(cases[i].name, cases[i].ramp, cases[i].target, cases[i].override, cases[i].out);
        say("  csv=%s\n", cases[i].csv);
    }
    judge_primary(&primary);
    say("sim complete\n");
    if (g_sum) fclose(g_sum);
    return 0;
}
