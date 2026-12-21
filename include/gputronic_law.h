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

/* 1 when the window closed on this tick. An empty window closes and leaves
 * rate_ema unchanged, so a zero rate is not mixed into the average. */
int gputronic_law_rate_tick(GPUtronicLawRate* r, float dt,
                            unsigned long long dpulse,
                            unsigned long long dpulse_t);

typedef struct {
    int window_closed;
    unsigned long long window_pulses;
    double empty_s;
    double win_s;
    double silence_after_s;
    int num_sm;
    float integral;
    int held_sms;
    int run_pi;
    int n_cmd;
    int state; /* 0 tracking, 1 hold, 2 stopped */
} GPUtronicLawSilence;

/* Empty windows hold the command and freeze the integral. After
 * silence_after_s of empty windows the command is the launch and the
 * integral is 0. A window with pulses clears the empty time. */
void gputronic_law_silence(GPUtronicLawSilence* s);

typedef struct {
    int counts;
    double rate_full;
    double rate_low;
    double scatter;
    int scatter_measured;
    unsigned long long side;
    unsigned long long pulses;
    unsigned long long residue;
    int side_checked;
    int admit;
} GPUtronicLawAdmit;

/* Admit when two counts show a drop larger than the scatter, the lower
 * rate is positive, and the side count agrees when side_checked is set. */
void gputronic_law_admit(GPUtronicLawAdmit* a);

#ifdef __cplusplus
}
#endif

#endif
