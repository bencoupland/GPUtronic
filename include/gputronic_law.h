/* Host control law. No CUDA types. Gold calls these so the GPU binary
 * and `make host-check` share one implementation. The formulas are the
 * ones in src/gputronic_gold.cu as of 379a43e. */
#ifndef GPUTRONIC_LAW_H
#define GPUTRONIC_LAW_H

#ifdef __cplusplus
extern "C" {
#endif

/* Same fraction as GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC. Gold static_asserts them equal. */
#define GPUTRONIC_LAW_INTEGRAL_SMS_FRAC 0.20f
/* Compiled opposing-sign integral scale. Gold uses this when GPUTRONIC_I_UNWIND is unset. */
#define GPUTRONIC_LAW_I_UNWIND 3.0f

typedef struct {
    float z_hat;
    float dzdt_hat;
    float P[2][2];
} GPUtronicLawKalman;

void gputronic_law_kalman_update(GPUtronicLawKalman* k, float z_meas, float dt);

/* 1 when GPUTRONIC_ICLAMP_SMS is set and positive. */
int gputronic_law_iclamp_sms_env(float* sms_out);

/* Config clamp if integral_clamp > 0, else the scaled 20% law, else 1.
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
    int smooth_db;     /* 1: P uses e shifted by the deadband; I still uses raw e */
    int slew_sms;      /* max SMs per slew step; 0 leaves the command unlimited */
    float slew_s;      /* seconds allowed for one slew step; 0 disables the limiter */
    float slew_credit; /* SMs the limiter may still apply; persisted across ticks */
    float i_unwind;    /* >1 scales the integral step when error and integral oppose; 0 or 1 keeps 1 */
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
    /* 0: interpolate Z to target_z, the compiled path.
     * 1: interpolate the measured rates to rate_ref / target_z.
     * sms_per_u stays the Z slope of the segment that brackets target_z. */
    int cal_rate;
} GPUtronicLawFit;

/* Prints the same [CAL] lines gold_fit_table printed. Writes n_ff and sms_per_u.
 * cal_rate 0 keeps the compiled Z interpolation. */
void gputronic_law_fit_table(GPUtronicLawFit* f);

typedef struct {
    int on;                    /* 0 leaves the command and the window unchanged */
    int armed;                 /* 1 only while the admitted closed loop is tracking */
    double win_s;              /* 0 uses 1.0 s */
    float band;                /* fraction of target rate; 0 uses 0.005 */
    int max_sms;               /* 0 uses 12; cap on |trim_sms| */
    int floor_n;
    int num_sm;
    float deadband;            /* per-tick deadband; trim waits until Z is inside it */
    float target_z;
    float z;
    float rate_ref;
    unsigned long long dpulse;
    float dt;
    unsigned long long win_pulses;
    double win_dt;
    int trim_sms;              /* SMs already applied; negative means fewer SMs */
    float n_ff;
    int held_sms;
    int moved;                 /* 1 when this call changed the count */
    float last_rate;           /* last completed window mean, pulses/s */
    int quiet_sms;             /* count the last trim set; restored after a short spike */
    int protect;               /* 1 while a short excursion restores quiet_sms */
    double out_s;              /* continuous time Z has been outside the deadband */
    double hold_s;             /* 0 uses 0.200 s; longer misses keep the PI count */
    int slew_sms;              /* restore step; 0 uses 1 */
    float slew_s;              /* seconds per restore step; 0 uses 0.004 */
    float slew_credit;         /* SMs the restore may still apply */
    int restored;              /* 1 when this call moved the count back toward quiet_sms */
} GPUtronicLawTrim;

/* Slow outer correction. Off unless on is set. Averages finished pulses over
 * about 1 s, then, only while Z is inside the per-tick deadband, moves the
 * held count and n_ff by 1 SM when that mean is outside the rate band.
 * After that move, a Z excursion shorter than hold_s puts the count back.
 * A miss that lasts hold_s keeps the count the PI reached. The integral is
 * not an input and is not changed. */
void gputronic_law_slow_trim(GPUtronicLawTrim* t);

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
    int pulsed;              /* 1 when this tick saw the pulse total rise */
    double gap_s;            /* time since the last pulse increase; on a pulse, the gap that just ended */
    double gap_tail_s;       /* longest completed gap since admission */
    double hold_after_s;     /* hold once the gap passes this; 0 uses 2 ms */
    double silence_after_s;  /* release floor; 0 uses 40 ms */
    int num_sm;
    float integral;
    int held_sms;
    int run_pi;
    int n_cmd;
    int state; /* 0 tracking, 1 hold, 2 stopped */
} GPUtronicLawSilence;

/* A tick with no pulse does not run the PI. A gap past hold_after_s
 * enters the hold. The learned gap does not delay that hold. Release
 * waits until the gap is past silence_after_s and past the longest gap
 * already seen, so a unit still finishing is not called silence. A pulse
 * clears the hold. The hold does not wait for a window. */
void gputronic_law_silence(GPUtronicLawSilence* s);

typedef struct {
    int pulsing;         /* 1 when pulses are still arriving */
    int silence_state;   /* plant change is ignored while silence holds */
    int at_launch;       /* 1 when the command is already the full launch */
    float rate_ema;
    float rate_ref;
    double low_s;        /* time the rate has stayed collapsed */
    double dt;
    double plant_after_s; /* 0 uses 0.25 s */
    int change;          /* 1 when a plant change has lasted long enough */
    float z;             /* Z the loop is holding; used by the second rule */
    float target_z;
    float z_band;        /* 0 uses 0.40 */
    double off_s;        /* time Z has stayed outside the band */
    double watch_s;      /* seconds since this admission */
    double settle_s;     /* 0 uses 4.0 s; the Z rule waits out the settle */
    double off_after_s;  /* 0 uses 1.0 s */
    int reason;          /* 0 none, 1 collapse, 2 Z stayed off the request, 3 return */
    /* Test only. Unset, the return check stays off and the two rules above
     * are unchanged. After a plant recalibration, Z that stays off the
     * request in the same direction for return_after_s, while the integral
     * is on the rail, recalibrates again even inside the 0.40 band. */
    int return_on;
    int saw_change;      /* 1 after a plant recalibration this run */
    float integral;
    float iclamp;
    float return_band;   /* 0 uses 0.08 */
    double return_s;     /* time the return miss has stayed in one direction */
    double return_after_s; /* 0 uses 1.0 s */
    int return_sign;     /* -1 Z below the request, +1 above, 0 not watching */
} GPUtronicLawPlant;

/* After admission, a rate that stays below one quarter of rate_ref, while
 * pulses continue and the count is already the launch, is a plant change.
 * A second rule covers either direction: after a settle, Z that stays more
 * than the band away from the request is also a plant change. Silence is a
 * separate path and does not count as a plant change.
 * The return check is off unless return_on is set. */
void gputronic_law_plant(GPUtronicLawPlant* p);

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
