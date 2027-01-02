/* =============================================================================
 * GPUtronic Gold — Public API
 * Version: 1.0.0-gold
 *
 * If a signal is not in GPUtronicControl, the device cannot see it.
 * Function list: docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md
 *
 * Names, not a claim that the GPU is a motor:
 *   Q — useful work rate, the pulse counter [F-04]
 *   Z — rate_ref / rate, about 1 at full speed [F-07]
 *   D — temperature and power, left to the stock driver
 *
 * Modes:
 *   Another kernel adds pulses and runs only active_sms SMs [F-03].
 *   Self-test: Gold launches gold_persistent_kernel [F-02].
 * ============================================================================= */

#ifndef GPUTRONIC_H
#define GPUTRONIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPUTRONIC_VERSION_MAJOR 1
#define GPUTRONIC_VERSION_MINOR 0
#define GPUTRONIC_VERSION_PATCH 0
#define GPUTRONIC_VERSION_STRING "1.0.0-gold"

/* RTX 5080 (GB203) defaults — override via config.num_sm after query.
 * Calibration constants are listed in docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md, section 4.
 * Changing them needs a new version number. */
#define GPUTRONIC_DEFAULT_NUM_SM 84
#define GPUTRONIC_DEFAULT_THREADS_PER_BLOCK 64
#define GPUTRONIC_DEFAULT_CONTROL_DT_US 10      /* control tick, not the rate window [F-05] */
/* Legacy sleep values. Gold no longer reads or writes them after create; they
 * are copied into the control block only for the transfer/episode plants,
 * whose kernels still honour throttle_sleep_ns. */
#define GPUTRONIC_DEFAULT_MAX_SLEEP_NS 500000
#define GPUTRONIC_DEFAULT_BASE_SLEEP_NS 5

/* Controller defaults. Calibration [F-09] measures a rate-vs-SM table at
 * calibration and sets the feed-forward SM count (n_ff) and sms_per_u (local
 * slope) from it. The law is two-sided around n_ff:
 *   u = Kp*e + Ki*I - Kd*dZ/dt,  n = n_ff - u*sms_per_u,  e = target - Z
 * Home is Z = 1: full launch, the loop out of the way. The gold, transfer, and
 * episode check gates command 1.5, because those gates pass only when the
 * closed rate falls below 90% of free run.
 * Compiled defaults on this tree: Kp 1.0, Ki 1.5, Kd 0, integral fraction 0.20,
 * an SM slew of 1 SM per 4 ms, and opposing-sign integral unwind k = 3.
 * GPUTRONIC_SLEW_SMS=0 or GPUTRONIC_SLEW_MS=0 turns the slew limiter off
 * for one run. GPUTRONIC_I_UNWIND=0 or 1 turns the unwind off.
 * Any other set GPUTRONIC_I_UNWIND value prints a [WARN] line and stays on 3.
 * GPUTRONIC_CAL_RATE=1 is a test switch. It picks n_ff by interpolating the
 * calibration rates to rate_ref / target_z. Unset keeps the Z interpolation.
 * Any other set value prints a [WARN] line and stays on the Z fit.
 * GPUTRONIC_SLOW_TRIM=1 is a test switch. It averages the pulse rate over
 * 1 s and, only while Z is inside the 0.08 deadband, moves the count and
 * n_ff by 1 SM when that mean is more than 0.5% from the target rate.
 * A Z excursion shorter than 200 ms then puts that count back. A miss
 * that lasts 200 ms keeps the count the PI reached. The trim stops at
 * 12 SMs from the calibrated start. Unset leaves the deadband hold.
 * Any other set value prints a [WARN] line and stays off. */
#define GPUTRONIC_GOLD_TARGET_Z 1.0f
#define GPUTRONIC_GOLD_KP 1.0f
#define GPUTRONIC_GOLD_KI 1.5f
#define GPUTRONIC_GOLD_KD 0.0f   /* see function frame note; 0 = dZ/dt logged only */
#define GPUTRONIC_GOLD_SLEW_SMS 1
#define GPUTRONIC_GOLD_SLEW_MS 4.0f
/* Integral clamp. 0 = scale after calibration so the integral's largest correction,
 * Ki * clamp * sms_per_u (in SMs), equals GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC of the
 * launch count (82-block launch -> 16.4 SMs). Set integral_clamp > 0 in the config
 * to override with a fixed value. Was a fixed 1.0. */
#define GPUTRONIC_GOLD_INTEGRAL_CLAMP 0.0f
#define GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC 0.20f
#define GPUTRONIC_GOLD_DEADBAND 0.08f   /* NEXT.md A3; 0.015 let the count walk on the 5080. GPUTRONIC_DEADBAND overrides */
#define GPUTRONIC_GOLD_PROBE_MS 300   /* per calibration point */
#define GPUTRONIC_GOLD_SENSOR_HYSTERESIS 0.02f  /* [F-16] */
#define GPUTRONIC_GOLD_Z_CEILING 10.0f
#define GPUTRONIC_GOLD_Z_FLOOR 0.3f

/* Two SMs stay free for the desktop. gputronic_create launches
 * device_sms - GPUTRONIC_OS_RESERVE_SMS blocks when the caller did not
 * ask for a smaller grid. GPUTRONIC_OS_RESERVE overrides the spare for
 * one run; unset keeps this default. The command never goes below
 * GPUTRONIC_SM_FLOOR. A quiet-idle sweep may still start at 4. */
#define GPUTRONIC_OS_RESERVE_SMS 2
#define GPUTRONIC_SM_FLOOR 2

/* ---- Shared control block [F-01] ----
 * Mapped pinned memory. Host writes the commands; the device adds pulses.
 * Telemetry snapshots are host-written; the kernel must run without them. */
struct GPUtronicControl {
    volatile unsigned int control_flags; /* bit0 STOP, bit1 PAUSE, bit2 RESET, bit3 LOAD [F-02] */
    volatile int throttle_sleep_ns;      /* legacy: read only by transfer/episode kernels */
    int max_sleep_ns;                    /* legacy: transfer/episode clamp */
    int base_sleep_ns;                   /* legacy: initial throttle_sleep_ns */
    /* Working-SM count. Lowest active_sms blocks issue and pulse.
     * 0 or >= num_sm means every launched SM. Never commanded below
     * GPUTRONIC_SM_FLOOR. num_sm is the launch count, after the OS reserve. */
    volatile int active_sms;
    /* Pulse total [F-04]. Device: atomicAdd only; never assign it from one SM. */
    volatile unsigned long long total_work_pulses;
    /* Host-written telemetry [F-07, F-08, F-10]. The kernel does not read these. */
    float target_z;
    float z_raw;
    float z_hat;
    float dzdt_hat;
    float rate_ema;
    float pm_error;
    float integral;
    int proactive_corrections;
    int control_hz_ema;
    int num_sm;
    /* ---- Tensor-core sensor [F-16] ----
     * Appended at the end so earlier offsets (used by Transfer/Episode) do
     * not move. Device: atomicAdd only on tensor_work_pulses. */
    volatile unsigned long long tensor_work_pulses;
    float z_cuda;            /* host: CUDA-core Z (rate_ref / rate) */
    float z_tensor;          /* host: tensor-core Z */
    float rate_tensor_ema;   /* host: tensor pulse rate, 8 ms window + EMA */
    int ctrl_sensor;         /* host: sensor driving the PI, 0 = CUDA, 1 = tensor */
    /* Synthetic load for tests T6/T7 (Gold kernel only). Appended at the end.
     * 1000 (or 0) = no load. At S > 1000 each pulsing warp emits 1000 pulses per
     * S units of work, so the pulse rate drops to 1000/S of normal: work per pulse
     * rises by S/1000 as seen by the sensors. Host writes, device reads. */
    volatile unsigned int work_scale_milli;
};

/* ---- Flags and handle ---- */
#define GPUTRONIC_FLAG_STOP 0x1u
#define GPUTRONIC_FLAG_PAUSE 0x2u
#define GPUTRONIC_FLAG_RESET 0x4u
#define GPUTRONIC_FLAG_LOAD 0x8u   /* T6/T7: kernel reads work_scale_milli only while set */
/* Gold test only. Off unless the host sets it after calibration.
 * GPUTRONIC_ACTIVE_PASSES or GPUTRONIC_ACTIVE_SMS then replaces the block-index gate. */
#define GPUTRONIC_FLAG_SELECT 0x10u
/* Gold test only. GPUTRONIC_RELAUNCH=1. Blocks leave the grid so the host
 * can launch again at the new count. Unset, the bit stays clear. */
#define GPUTRONIC_FLAG_RETIRE 0x20u

typedef struct GPUtronicHandle GPUtronicHandle;

typedef struct GPUtronicConfig {
    int num_sm;              /* 0 = query device */
    int threads_per_block;   /* default 64 */
    int control_dt_us;       /* default 10 (=100 kHz *path*) */
    int max_sleep_ns;
    int base_sleep_ns;
    float target_z;
    float kp;
    float ki;
    float kd;                /* dZ/dt gain (Kalman slope); default 0 */
    float integral_clamp;    /* > 0 fixed; <= 0 scaled to SM count after calibration */
    float deadband;
    float z_ceiling;
    float z_floor;
    int enable_kalman;       /* Kalman filter on Z [F-08] */
    int launch_selftest_kernel; /* 1 = launch self-test kernel [F-02]; 0 = another kernel [F-03] */
    int probe_ms;            /* ms per calibration point, default 300 [F-09] */
    int enable_tensor_sensor; /* 1 = add a wmma warp and a second Z [F-16]. Gold default is 0.
                               * GPUTRONIC_TENSOR_SENSOR=1 turns it on. Forced off for other
                               * kernels and for GPUs below sm_70. */
    float sensor_hysteresis; /* Z margin before switching sensors, default 0.02 */
    int sensor_rule;         /* 0 = follow the higher Z (default), 1 = follow the lower Z [F-16] */
    int reserve_sms;         /* extra SMs kept on above the calibrated starting count, default 0 */
    const char* csv_path;    /* NULL = results/gputronic_gold.csv */
} GPUtronicConfig;

/* ---- Configuration ---- */

/* Fill config with Gold calibration defaults. */
void gputronic_config_gold(GPUtronicConfig* cfg);

/* ---- Lifecycle [F-12] ---- */
GPUtronicHandle* gputronic_create(const GPUtronicConfig* cfg);
int gputronic_start(GPUtronicHandle* h);   /* control thread, plus self-test kernel if configured [F-02] */
void gputronic_stop(GPUtronicHandle* h);
void gputronic_destroy(GPUtronicHandle* h);

/* ---- Runtime ---- */
void gputronic_set_target(GPUtronicHandle* h, float target_z);
void gputronic_set_gains(GPUtronicHandle* h, float kp, float ki);
void gputronic_set_kd(GPUtronicHandle* h, float kd);
void gputronic_set_deadband(GPUtronicHandle* h, float deadband);
void gputronic_set_open_loop_sms(GPUtronicHandle* h, int n); /* <0 closed loop, 0 all, else working SMs */
/* Zero total_work_pulses, per-SM counters and host rate state. Blocks up to
 * ~50 ms. rate_ref and the calibration table are kept. Returns 0 on success. */
int gputronic_reset_counters(GPUtronicHandle* h);
float gputronic_get_z(const GPUtronicHandle* h);
float gputronic_get_z_raw(const GPUtronicHandle* h);
float gputronic_get_rate(const GPUtronicHandle* h);
int gputronic_get_active_sms(const GPUtronicHandle* h);
/* Check reporting only. Averages z_hat on every control tick from begin to end.
 * Does not change the law, the gate, or the CSV. */
void gputronic_check_window_begin(GPUtronicHandle* h);
void gputronic_check_window_end(GPUtronicHandle* h);
float gputronic_check_window_mean(const GPUtronicHandle* h);
unsigned long long gputronic_check_window_samples(const GPUtronicHandle* h);
double gputronic_check_window_span_s(const GPUtronicHandle* h);
/* Two-sensor telemetry [F-16]. Tensor values are 0 when the sensor is off. */
float gputronic_get_z_cuda(const GPUtronicHandle* h);
float gputronic_get_z_tensor(const GPUtronicHandle* h);
float gputronic_get_rate_tensor(const GPUtronicHandle* h);
int gputronic_get_ctrl_sensor(const GPUtronicHandle* h);   /* 0 CUDA, 1 tensor */
struct GPUtronicControl* gputronic_get_control(GPUtronicHandle* h);
/* Mapped page of one physical %smid per launched block. NULL if create
 * could not allocate it. Kernels write it once, from thread 0. */
unsigned int* gputronic_smid_device(GPUtronicHandle* h);
/* Print the block-to-smid map and the device SM ids that got no block. */
void gputronic_log_smids(GPUtronicHandle* h);

/* Host-side pulse [F-03, F-04]. Host atomic add (__sync_fetch_and_add). Only
 * coherent with concurrent device atomicAdd on platforms with
 * hostNativeAtomicSupported; otherwise do not mix with a pulsing kernel. */
void gputronic_pulse(GPUtronicHandle* h, unsigned long long units);

int gputronic_zero_copy_ok(const GPUtronicHandle* h);
void gputronic_print_status(const GPUtronicHandle* h, int elapsed_s);

#ifdef __cplusplus
}
#endif

#endif /* GPUTRONIC_H */
