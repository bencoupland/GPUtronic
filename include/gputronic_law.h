/* Host control law. No CUDA types. Gold calls these so the GPU binary
 * and `make host-check` share one implementation. The formulas are the
 * ones in src/gputronic_gold.cu as of 379a43e. */
#ifndef GPUTRONIC_LAW_H
#define GPUTRONIC_LAW_H

#ifdef __cplusplus
extern "C" {
#endif

/* Same fraction as GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC. Gold static_asserts them equal. */
#define GPUTRONIC_LAW_INTEGRAL_SMS_FRAC 0.04f

typedef struct {
    float z_hat;
    float dzdt_hat;
    float P[2][2];
} GPUtronicLawKalman;

void gputronic_law_kalman_update(GPUtronicLawKalman* k, float z_meas, float dt);

/* 1 when GPUTRONIC_ICLAMP_SMS is set and positive. */
int gputronic_law_iclamp_sms_env(float* sms_out);

/* Config clamp if integral_clamp > 0, else the scaled 4% law, else 1.
 * A valid SM override wins. */
float gputronic_law_iclamp(float ki, float sms_per_u, int num_sm,
                           float integral_clamp, int sms_override_valid,
                           float sms_override);

typedef struct {
    float target_z;
    float kp;
    float ki;
    float kd;
    float deadband;
    float n_ff;
    float sms_per_u;
    float integral;
    float iclamp;
    float dzdt_hat;
    float z;
    int held_sms;
    int num_sm;
    int sm_floor;
    float last_p_term;
    unsigned long long st_ticks;
    unsigned long long st_db_skip;
    unsigned long long st_int_upd;
    unsigned long long st_rail;
    unsigned long long st_moves;
    unsigned long long st_p_only;
    int n_cmd;
    float error;
} GPUtronicLawPi;

/* One closed-loop tick. Does not apply the caller's final floor clamp.
 * Move counts use that clamp, matching control_thread. */
void gputronic_law_pi_tick(GPUtronicLawPi* s, float dt);

typedef struct {
    int num_sm;
    float target_z;
    int n_probe;
    const int* probe_n;
    const double* rates;
    double rate_ref;
    const char* label;
    float n_ff;
    float sms_per_u;
} GPUtronicLawFit;

/* Prints the same [CAL] lines gold_fit_table printed. Writes n_ff and sms_per_u. */
void gputronic_law_fit_table(GPUtronicLawFit* f);

typedef struct {
    unsigned long long win_pulses;
    unsigned long long win_pulses_t;
    double win_dt;
    double win_s;
    float rate_ema;
    float rate_ema_t;
    unsigned long long last_win_pulses;
} GPUtronicLawRate;

/* 1 when the window closed on this tick. */
int gputronic_law_rate_tick(GPUtronicLawRate* r, float dt,
                            unsigned long long dpulse,
                            unsigned long long dpulse_t);

/* Nineteenth pass replaces pi_tick. This pass wires only the current tick.
 * The plant and the caller's SM clamp stay outside the hook. */
typedef void (*GPUtronicLawPiFn)(GPUtronicLawPi* s, float dt);
typedef struct {
    GPUtronicLawPiFn pi_tick;
} GPUtronicLawVtable;

#ifdef __cplusplus
}
#endif

static inline GPUtronicLawVtable gputronic_law_vtable_current(void) {
    GPUtronicLawVtable v;
    v.pi_tick = gputronic_law_pi_tick;
    return v;
}

#endif
