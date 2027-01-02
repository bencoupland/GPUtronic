/* CPU checks for the extracted law. Expected bits were computed independently
 * of this file (float32 round-to-nearest after each operation) and confirmed
 * by compiling the same formulas with gcc -O2 and nvcc -O3. */
#include "gputronic_law.h"

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

static int g_fail;

static uint32_t bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void expect_int(const char* name, int got, int want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s got %d want %d\n", name, got, want);
        g_fail++;
    }
}

static void expect_bits(const char* name, float got, uint32_t want) {
    uint32_t u = bits(got);
    if (u != want) {
        fprintf(stderr, "FAIL %s got %08x (%g) want %08x\n", name, u, (double)got, want);
        g_fail++;
    }
}

static GPUtronicLawPi base_pi(void) {
    GPUtronicLawPi s;
    memset(&s, 0, sizeof s);
    s.target_z = 1.5f;
    s.kp = 0.55f;
    s.ki = 0.08f;
    s.kd = 0.0f;
    s.deadband = 0.08f;
    s.n_ff = 56.0f;
    s.sms_per_u = 30.0f;
    s.iclamp = 1.0f;
    s.held_sms = 56;
    s.num_sm = 82;
    s.sm_floor = 2;
    return s;
}

static void test_deadband_holds(void) {
    GPUtronicLawPi s = base_pi();
    s.z = 1.45f; /* error 0.05, inside 0.08 */
    s.integral = 0.4f;
    s.held_sms = 54;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("db n", s.n_cmd, 54);
    expect_bits("db i", s.integral, bits(0.4f));
    expect_int("db skip", (int)s.st_db_skip, 1);
    expect_int("db ticks", (int)s.st_ticks, 1);
    expect_int("db moves", (int)s.st_moves, 0);
    expect_int("db iupd", (int)s.st_int_upd, 0);
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("db2 n", s.n_cmd, 54);
    expect_bits("db2 i", s.integral, bits(0.4f));
    expect_int("db2 skip", (int)s.st_db_skip, 2);
}

static void test_smooth_deadband_p(void) {
    /* 0.25 is exact in binary, so |error| == deadband is exact.
     * P is 0 at the edge. The integral still uses the raw error. */
    GPUtronicLawPi s = base_pi();
    s.smooth_db = 1;
    s.target_z = 1.0f;
    s.deadband = 0.25f;
    s.z = 0.75f; /* error 0.25 */
    s.held_sms = 56;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_bits("edge+ p", s.last_p_term, 0x00000000u);
    expect_int("edge+ n", s.n_cmd, 56);
    expect_int("edge+ iupd", (int)s.st_int_upd, 1);

    s = base_pi();
    s.smooth_db = 1;
    s.target_z = 1.0f;
    s.deadband = 0.25f;
    s.z = 1.25f; /* error -0.25 */
    s.held_sms = 56;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_bits("edge- p", s.last_p_term, 0x00000000u);
    expect_int("edge- n", s.n_cmd, 56);

    /* Just outside, P uses the shifted error. z 1.30, error 0.20,
     * err_p 0.12, u_p 0.066, n_cmd 54. Raw-e P would have asked for 53. */
    s = base_pi();
    s.smooth_db = 1;
    s.z = 1.30f;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("ramp n", s.n_cmd, 54);
    expect_bits("ramp i", s.integral, 0x360637bfu);
}

static void test_slew_limits_and_winds_integral(void) {
    /* Hard law, z 1.30, asks for 53 from 56. Slew 1 SM / 4 ms allows 55.
     * The unmet request still winds the integral. The same tick without
     * slew updates the integral to 0x360637bf. */
    GPUtronicLawPi s = base_pi();
    s.slew_sms = 1;
    s.slew_s = 0.004f;
    s.slew_credit = 1.0f;
    s.z = 1.30f;
    s.held_sms = 56;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("slew1 n", s.n_cmd, 55);
    expect_bits("slew1 i", s.integral, 0x360637bfu);
    expect_int("slew1 iupd", (int)s.st_int_upd, 1);
    expect_int("slew1 moves", (int)s.st_moves, 1);

    s.held_sms = s.n_cmd;
    /* 1 ms ticks refill 0.25 SM. Three ticks stay short of the next SM.
     * Each of those ticks still adds error * dt to the integral. */
    for (int i = 0; i < 3; i++) {
        gputronic_law_pi_tick(&s, 0.001f);
        s.held_sms = s.n_cmd;
    }
    expect_int("slew wait n", s.n_cmd, 55);
    expect_int("slew wait iupd", (int)s.st_int_upd, 4);
    gputronic_law_pi_tick(&s, 0.001f);
    expect_int("slew2 n", s.n_cmd, 54);

    /* A request below the floor stays inside [floor, launch], and the
     * integral stays put because the physical rail is saturated. */
    s = base_pi();
    s.slew_sms = 1;
    s.slew_s = 0.004f;
    s.slew_credit = 1.0f;
    s.n_ff = 3.0f;
    s.sms_per_u = 80.0f;
    s.z = 1.0f;
    s.held_sms = 3;
    gputronic_law_pi_tick(&s, 0.01f);
    expect_int("slew floor n", s.n_cmd, 2);
    expect_bits("slew floor i", s.integral, 0x00000000u);
    expect_int("slew floor iupd", (int)s.st_int_upd, 0);
}

static void test_positive_error_drops(void) {
    /* target 1.5, z 1.30, dt 1e-5, integral 0 -> n_cmd 53, integral 0x360637bf */
    GPUtronicLawPi s = base_pi();
    s.z = 1.30f;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("drop n", s.n_cmd, 53);
    expect_bits("drop i", s.integral, 0x360637bfu);
    expect_int("drop err sign", s.error > 0.0f, 1);
    expect_int("drop moves", (int)s.st_moves, 1);
    expect_int("drop iupd", (int)s.st_int_upd, 1);
    expect_int("drop rail", (int)s.st_rail, 0);
}

static void test_negative_error_raises(void) {
    /* target 1.5, z 1.70, dt 1e-5, integral 0 -> n_cmd 59, integral 0xb60637bf */
    GPUtronicLawPi s = base_pi();
    s.z = 1.70f;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("raise n", s.n_cmd, 59);
    expect_bits("raise i", s.integral, 0xb60637bfu);
    expect_int("raise err sign", s.error < 0.0f, 1);
    expect_int("raise moves", (int)s.st_moves, 1);
}

static void test_integral_clamps(void) {
    /* error 0.5, dt 1, integral 0.9, iclamp 1 -> integral 1, n_cmd 45 */
    GPUtronicLawPi s = base_pi();
    s.z = 1.0f;
    s.integral = 0.9f;
    gputronic_law_pi_tick(&s, 1.0f);
    expect_int("clamp n", s.n_cmd, 45);
    expect_bits("clamp i", s.integral, 0x3f800000u);
    expect_int("clamp rail", (int)s.st_rail, 1);
    expect_int("clamp iupd", (int)s.st_int_upd, 1);
}

static void test_i_unwind_only_when_signs_oppose(void) {
    /* Compiled default k = 3 triples an opposing-sign increment and leaves
     * a same-sign step alone. Explicit 0 or 1 gives the unscaled step.
     * A scaled step that would cross zero is clamped to zero when the
     * unscaled step would have stayed on the same side. */
    GPUtronicLawPi s = base_pi();
    s.z = 1.30f;
    s.integral = -0.12f;
    s.i_unwind = GPUTRONIC_LAW_I_UNWIND;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_bits("unwind opp i", s.integral,
                bits(-0.12f + GPUTRONIC_LAW_I_UNWIND * (1.5f - 1.30f) * 1e-5f));

    s = base_pi();
    s.z = 1.30f;
    s.integral = 0.12f;
    s.i_unwind = GPUTRONIC_LAW_I_UNWIND;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_bits("unwind same i", s.integral, bits(0.12f + (1.5f - 1.30f) * 1e-5f));

    s = base_pi();
    s.z = 1.30f;
    s.integral = -0.12f;
    s.i_unwind = 0.0f;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_bits("unwind off0 i", s.integral, bits(-0.12f + (1.5f - 1.30f) * 1e-5f));

    s = base_pi();
    s.z = 1.30f;
    s.integral = -0.12f;
    s.i_unwind = 1.0f;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_bits("unwind off1 i", s.integral, bits(-0.12f + (1.5f - 1.30f) * 1e-5f));

    s = base_pi();
    s.z = 1.30f;
    s.integral = -0.005f;
    s.i_unwind = GPUTRONIC_LAW_I_UNWIND;
    gputronic_law_pi_tick(&s, 0.01f);
    expect_bits("unwind zero i", s.integral, bits(0.0f));
}

static void test_anti_windup_holds_integral(void) {
    /* Trial count below the floor while error is positive: integral stays. */
    GPUtronicLawPi s = base_pi();
    s.n_ff = 3.0f;
    s.sms_per_u = 80.0f;
    s.z = 1.0f; /* error 0.5 */
    s.held_sms = 3;
    gputronic_law_pi_tick(&s, 0.01f);
    expect_int("sat n", s.n_cmd, -19);
    expect_bits("sat i", s.integral, 0x00000000u);
    expect_int("sat iupd", (int)s.st_int_upd, 0);
    expect_int("sat p only", (int)s.st_p_only, 1);
}

static void test_iclamp_scaled(void) {
    /* Ki 0.08, sms_per_u 30, 82 SMs, no override, config clamp 0.
     * 0.20 * 82 / (0.08 * 30) = 6.8333335 (0x40daaaab). */
    float c = gputronic_law_iclamp(0.08f, 30.0f, 82, 0.0f, 0, 0.0f);
    expect_bits("scaled", c, 0x40daaaabu);
    float fixed = gputronic_law_iclamp(0.08f, 30.0f, 82, 1.25f, 0, 0.0f);
    expect_bits("config", fixed, bits(1.25f));
    float over = gputronic_law_iclamp(0.08f, 30.0f, 82, 1.25f, 1, 15.0f);
    /* 15 / (0.08*30) in float32 is one ulp above the 6.25 literal. */
    expect_bits("override", over, 0x40c80001u);
}

static void test_kalman_moves_toward_measurement(void) {
    GPUtronicLawKalman k;
    memset(&k, 0, sizeof k);
    k.z_hat = 1.0f;
    k.P[0][0] = 1.0f;
    k.P[1][1] = 1.0f;
    gputronic_law_kalman_update(&k, 1.2f, 0.01f);
    expect_bits("kz", k.z_hat, 0x3f9925d3u);
    expect_bits("kdz", k.dzdt_hat, 0x3b00a406u);
    if (!isfinite(k.z_hat) || !isfinite(k.dzdt_hat)) {
        fprintf(stderr, "FAIL kalman not finite\n");
        g_fail++;
    }
    if (!(k.z_hat > 1.0f && k.z_hat < 1.2f)) {
        fprintf(stderr, "FAIL kalman did not move toward 1.2 (z=%g)\n", (double)k.z_hat);
        g_fail++;
    }
}

static void test_rate_window(void) {
    GPUtronicLawRate r;
    memset(&r, 0, sizeof r);
    r.win_s = 0.008;
    int closed = gputronic_law_rate_tick(&r, 0.004f, 100, 0);
    expect_int("win open", closed, 0);
    expect_bits("ema still", r.rate_ema, 0x00000000u);
    closed = gputronic_law_rate_tick(&r, 0.004f, 300, 0);
    expect_int("win close", closed, 1);
    /* 400 pulses over two 0.004f ticks. The summed time is just over 0.008 s
     * and the rate is 0x47434fff. The first closed window copies that rate. */
    expect_bits("ema first", r.rate_ema, 0x47434fffu);
    expect_int("last pulses", (int)r.last_win_pulses, 400);
    closed = gputronic_law_rate_tick(&r, 0.01f, 500, 0);
    expect_int("win2", closed, 1);
    /* Next window is 50000. 0.70*previous + 0.30*50000 rounds back to the same bits. */
    expect_bits("ema hold", r.rate_ema, 0x47434fffu);
}

static void test_empty_window_holds_rate(void) {
    GPUtronicLawRate r;
    memset(&r, 0, sizeof r);
    r.win_s = 0.008;
    gputronic_law_rate_tick(&r, 0.008f, 400, 0);
    uint32_t held = bits(r.rate_ema);
    int closed = gputronic_law_rate_tick(&r, 0.008f, 0, 0);
    expect_int("empty close", closed, 1);
    expect_int("empty pulses", (int)r.last_win_pulses, 0);
    expect_bits("empty ema", r.rate_ema, held);
}

static void test_silence_hold_then_stop(void) {
    GPUtronicLawSilence s;
    memset(&s, 0, sizeof s);
    s.hold_after_s = 0.002;
    s.silence_after_s = 0.040;
    s.num_sm = 82;
    s.integral = -0.4f;
    s.held_sms = 60;
    s.gap_s = 0.001;
    gputronic_law_silence(&s);
    expect_int("short pi", s.run_pi, 0);
    expect_int("short n", s.n_cmd, 60);
    expect_int("short state", s.state, 0);

    /* A late tick with no pulse holds before any window has to close.
     * A stall that already lengthened the learned gap must not delay this. */
    s.gap_tail_s = 0.006;
    s.gap_s = 0.0055;
    gputronic_law_silence(&s);
    expect_int("hold pi", s.run_pi, 0);
    expect_int("hold n", s.n_cmd, 60);
    expect_bits("hold i", s.integral, bits(-0.4f));
    expect_int("hold state", s.state, 1);

    /* 16 ms is still inside a unit that long. Do not release. */
    s.gap_s = 0.016;
    gputronic_law_silence(&s);
    expect_int("unit pi", s.run_pi, 0);
    expect_int("unit n", s.n_cmd, 60);
    expect_bits("unit i", s.integral, bits(-0.4f));
    expect_int("unit state", s.state, 1);

    s.gap_s = 0.041;
    gputronic_law_silence(&s);
    expect_int("stop pi", s.run_pi, 0);
    expect_int("stop n", s.n_cmd, 82);
    expect_bits("stop i", s.integral, 0x00000000u);
    expect_int("stop state", s.state, 2);

    s.pulsed = 1;
    s.gap_s = 0.052;
    s.held_sms = 82;
    gputronic_law_silence(&s);
    expect_int("resume pi", s.run_pi, 1);
    expect_int("resume state", s.state, 0);
    expect_bits("resume i", s.integral, 0x00000000u);
    if (!(s.gap_tail_s > 0.051 && s.gap_tail_s < 0.053)) {
        fprintf(stderr, "FAIL tail got %g\n", s.gap_tail_s);
        g_fail++;
    }

    /* After a 16 ms gap has been seen, a 20 ms gap still holds. */
    s.pulsed = 0;
    s.gap_tail_s = 0.016;
    s.integral = -0.2f;
    s.held_sms = 48;
    s.gap_s = 0.020;
    gputronic_law_silence(&s);
    expect_int("learned hold", s.state, 1);
    expect_int("learned n", s.n_cmd, 48);
    expect_bits("learned i", s.integral, bits(-0.2f));
}

static void test_plant_change(void) {
    GPUtronicLawPlant p;
    memset(&p, 0, sizeof p);
    p.pulsing = 1;
    p.at_launch = 1;
    p.rate_ema = 350000.0f;
    p.rate_ref = 530000.0f;
    p.dt = 0.01;
    p.plant_after_s = 0.25;
    gputronic_law_plant(&p);
    expect_int("healthy", p.change, 0);
    if (p.low_s != 0.0) {
        fprintf(stderr, "FAIL healthy low_s %g\n", p.low_s);
        g_fail++;
    }

    p.rate_ema = 14000.0f;
    p.rate_ref = 548000.0f;
    for (int i = 0; i < 24; i++) gputronic_law_plant(&p);
    expect_int("short collapse", p.change, 0);
    gputronic_law_plant(&p);
    expect_int("sustained collapse", p.change, 1);

    p.silence_state = 1;
    gputronic_law_plant(&p);
    expect_int("silence not plant", p.change, 0);

    p.silence_state = 0;
    p.pulsing = 0;
    p.low_s = 1.0;
    gputronic_law_plant(&p);
    expect_int("no pulse", p.change, 0);

    p.pulsing = 1;
    p.at_launch = 0;
    p.low_s = 1.0;
    gputronic_law_plant(&p);
    expect_int("not launch", p.change, 0);

    /* Z rule. The collapse fields stay healthy so only the second rule can fire. */
    memset(&p, 0, sizeof p);
    p.pulsing = 1;
    p.rate_ema = 350000.0f;
    p.rate_ref = 530000.0f;
    p.z = 1.48f;
    p.target_z = 1.5f;
    p.watch_s = 5.0;
    p.dt = 0.01;
    gputronic_law_plant(&p);
    expect_int("z inside band", p.change, 0);

    p.z = 2.48f;
    p.watch_s = 2.0;
    p.off_s = 0.0;
    for (int i = 0; i < 120; i++) gputronic_law_plant(&p);
    expect_int("z miss during settle", p.change, 0);

    p.watch_s = 5.0;
    p.off_s = 0.0;
    for (int i = 0; i < 99; i++) gputronic_law_plant(&p);
    expect_int("short z miss", p.change, 0);
    gputronic_law_plant(&p);
    expect_int("sustained slow z miss", p.change, 1);
    expect_int("slow z reason", p.reason, 2);

    p.z = 0.32f;
    p.off_s = 0.0;
    p.at_launch = 0;
    for (int i = 0; i < 100; i++) gputronic_law_plant(&p);
    expect_int("sustained fast z miss", p.change, 1);
    expect_int("fast z reason", p.reason, 2);

    p.silence_state = 1;
    p.off_s = 2.0;
    gputronic_law_plant(&p);
    expect_int("silence not z miss", p.change, 0);
}

static void test_plant_return(void) {
    GPUtronicLawPlant p;
    memset(&p, 0, sizeof p);
    p.pulsing = 1;
    p.rate_ema = 21480474.0f;
    p.rate_ref = 21480474.0f;
    p.z = 1.17f;
    p.target_z = 1.5f;
    p.watch_s = 20.0;
    p.dt = 0.01;
    p.integral = 0.452f;
    p.iclamp = 0.452f;
    p.saw_change = 1;
    /* Unset, the 0.33 miss stays inside the 0.40 band. */
    for (int i = 0; i < 120; i++) gputronic_law_plant(&p);
    expect_int("return off stays stuck", p.change, 0);

    p.return_on = 1;
    p.saw_change = 0;
    p.return_s = 0.0;
    p.return_sign = 0;
    for (int i = 0; i < 120; i++) gputronic_law_plant(&p);
    expect_int("return needs a prior change", p.change, 0);

    p.saw_change = 1;
    p.integral = 0.10f;
    p.return_s = 0.0;
    p.return_sign = 0;
    for (int i = 0; i < 120; i++) gputronic_law_plant(&p);
    expect_int("return needs the rail", p.change, 0);

    p.integral = 0.452f;
    p.z = 1.48f;
    p.return_s = 0.0;
    p.return_sign = 0;
    for (int i = 0; i < 120; i++) gputronic_law_plant(&p);
    expect_int("return ignores a hold near the request", p.change, 0);

    p.z = 1.17f;
    p.return_s = 0.0;
    p.return_sign = 0;
    for (int i = 0; i < 99; i++) gputronic_law_plant(&p);
    expect_int("short return miss", p.change, 0);
    gputronic_law_plant(&p);
    expect_int("stranded return", p.change, 1);
    expect_int("return reason", p.reason, 3);

    p.change = 0;
    p.reason = 0;
    p.silence_state = 1;
    p.return_s = 2.0;
    gputronic_law_plant(&p);
    expect_int("silence not return", p.change, 0);

    /* A direction change restarts the return timer. */
    p.silence_state = 0;
    p.z = 1.17f;
    p.return_s = 0.0;
    p.return_sign = 0;
    for (int i = 0; i < 50; i++) gputronic_law_plant(&p);
    p.z = 1.83f;
    gputronic_law_plant(&p);
    expect_int("return direction reset", p.change, 0);
    for (int i = 0; i < 98; i++) gputronic_law_plant(&p);
    expect_int("return after flip still short", p.change, 0);
}

static void test_admit_slope_and_side(void) {
    GPUtronicLawAdmit a;
    memset(&a, 0, sizeof a);
    a.counts = 2;
    a.rate_full = 1000000.0;
    a.rate_low = 1000000.0;
    a.scatter = 10000.0;
    a.scatter_measured = 1;
    gputronic_law_admit(&a);
    expect_int("flat", a.admit, 0);

    a.rate_low = 500000.0;
    gputronic_law_admit(&a);
    expect_int("slope", a.admit, 1);

    a.counts = 1;
    gputronic_law_admit(&a);
    expect_int("one count", a.admit, 0);

    a.counts = 2;
    a.rate_low = 0.0;
    gputronic_law_admit(&a);
    expect_int("low zero", a.admit, 0);

    a.rate_low = 500000.0;
    a.side_checked = 1;
    a.side = 1000;
    a.pulses = 1000;
    a.residue = 10;
    gputronic_law_admit(&a);
    expect_int("side agree", a.admit, 1);

    a.pulses = 500;
    gputronic_law_admit(&a);
    expect_int("side skip", a.admit, 0);
}

static void test_fit_table(void) {
    int probe_n[1] = {41};
    double rates[1] = {50.0}; /* rate_ref 100 -> Z = 2 at 41 SMs */
    GPUtronicLawFit f;
    memset(&f, 0, sizeof f);
    f.num_sm = 82;
    f.target_z = 1.5f;
    f.n_probe = 1;
    f.probe_n = probe_n;
    f.rates = rates;
    f.rate_ref = 100.0;
    f.label = "cuda";
    fflush(stdout);
    int saved = dup(1);
    FILE* nul = freopen("/dev/null", "w", stdout);
    (void)nul;
    gputronic_law_fit_table(&f);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    expect_bits("fit n", f.n_ff, 0x42760000u); /* 61.5 */
    expect_bits("fit spu", f.sms_per_u, 0x42240000u); /* 41 */
}

static void fit_quiet(GPUtronicLawFit* f) {
    fflush(stdout);
    int saved = dup(1);
    FILE* nul = freopen("/dev/null", "w", stdout);
    (void)nul;
    gputronic_law_fit_table(f);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
}

static float z_fit_n(double rate_ref, float target_z, const int* ns, const double* rates, int m) {
    float zs[8];
    zs[0] = 1.0f;
    for (int i = 1; i < m; i++) zs[i] = (float)(rate_ref / rates[i]);
    for (int i = 0; i + 1 < m; i++) {
        float za = zs[i], zb = zs[i + 1];
        if ((target_z >= za && target_z <= zb) || (target_z <= za && target_z >= zb)) {
            float span = zb - za;
            float frac = (fabsf(span) > 1e-6f) ? (target_z - za) / span : 0.0f;
            return (float)ns[i] + frac * (float)(ns[i + 1] - ns[i]);
        }
    }
    return (target_z <= zs[0]) ? (float)ns[0] : (float)ns[m - 1];
}

static float rate_fit_n(double rate_ref, float target_z, const int* ns, const double* rates, int m) {
    double target = rate_ref / (double)target_z;
    for (int i = 0; i + 1 < m; i++) {
        double ra = rates[i], rb = rates[i + 1];
        if ((target >= ra && target <= rb) || (target <= ra && target >= rb)) {
            double span = rb - ra;
            double frac = (fabs(span) > 1e-6) ? (target - ra) / span : 0.0;
            return (float)ns[i] + (float)frac * (float)(ns[i + 1] - ns[i]);
        }
    }
    return (target >= rates[0]) ? (float)ns[0] : (float)ns[m - 1];
}

static void check_saved_table(const char* name, double rate_ref, const double* probe_rates) {
    int probe_n[4] = {61, 41, 20, 2};
    int ns[5] = {82, 61, 41, 20, 2};
    double rates[5] = {rate_ref, probe_rates[0], probe_rates[1], probe_rates[2], probe_rates[3]};
    GPUtronicLawFit f;
    memset(&f, 0, sizeof f);
    f.num_sm = 82;
    f.target_z = 1.5f;
    f.n_probe = 4;
    f.probe_n = probe_n;
    f.rates = probe_rates;
    f.rate_ref = rate_ref;
    f.label = name;
    f.cal_rate = 0;
    fit_quiet(&f);
    float want_z = z_fit_n(rate_ref, 1.5f, ns, rates, 5);
    float spu = f.sms_per_u;
    if (fabsf(f.n_ff - want_z) > 1e-4f) {
        fprintf(stderr, "FAIL %s default n_ff got %.4f want %.4f\n", name, f.n_ff, want_z);
        g_fail++;
    }
    f.cal_rate = 1;
    f.n_ff = 0.0f;
    f.sms_per_u = 0.0f;
    fit_quiet(&f);
    float want_r = rate_fit_n(rate_ref, 1.5f, ns, rates, 5);
    if (fabsf(f.n_ff - want_r) > 1e-4f) {
        fprintf(stderr, "FAIL %s cal_rate n_ff got %.4f want %.4f\n", name, f.n_ff, want_r);
        g_fail++;
    }
    if (fabsf(f.sms_per_u - spu) > 1e-4f) {
        fprintf(stderr, "FAIL %s slope changed %.4f -> %.4f\n", name, spu, f.sms_per_u);
        g_fail++;
    }
    if (!(want_r < want_z - 0.2f)) {
        fprintf(stderr, "FAIL %s rate fit did not sit below the Z fit: %.4f vs %.4f\n",
                name, want_r, want_z);
        g_fail++;
    }
}

static void test_fit_saved_tables(void) {
    /* Pass 55 holds, closed-loop rate_ref and the four probe rates. */
    const double p55_off1[] = {36189538.5, 25173035.2, 12293646.3, 1198120.0};
    const double p55_on1[] = {35571208.0, 24039400.7, 11488458.1, 1143643.4};
    const double p55_off2[] = {36976197.4, 24911274.5, 11991092.9, 1220129.8};
    const double p55_on2[] = {32481475.0, 23899205.4, 11500319.4, 1143326.8};
    const double p55_on3[] = {34756457.7, 23449778.7, 11699173.7, 1147677.4};
    const double p55_off3[] = {36228226.0, 24871485.6, 12264615.9, 1228931.1};
    /* Pass 54 holds. */
    const double p54_a1[] = {34164971.6, 23722128.7, 11579032.4, 1114389.3};
    const double p54_b1[] = {34573519.1, 23114245.8, 11276277.0, 1161197.4};
    const double p54_b2[] = {36983030.8, 25175579.9, 12301383.0, 1218417.1};
    const double p54_a2[] = {36975186.0, 24948068.4, 11946256.3, 1222003.8};
    check_saved_table("p55-off1", 49498080.0, p55_off1);
    check_saved_table("p55-on1", 46518584.0, p55_on1);
    check_saved_table("p55-off2", 49090424.0, p55_off2);
    check_saved_table("p55-on2", 46955196.0, p55_on2);
    check_saved_table("p55-on3", 46966036.0, p55_on3);
    check_saved_table("p55-off3", 49498456.0, p55_off3);
    check_saved_table("p54-a1", 46348188.0, p54_a1);
    check_saved_table("p54-b1", 45751516.0, p54_b1);
    check_saved_table("p54-b2", 49226136.0, p54_b2);
    check_saved_table("p54-a2", 49467820.0, p54_a2);
}

static void trim_feed(GPUtronicLawTrim* t, double rate, int ticks, float dt) {
    t->dt = dt;
    t->dpulse = (unsigned long long)(rate * (double)dt + 0.5);
    for (int i = 0; i < ticks; i++)
        gputronic_law_slow_trim(t);
}

static GPUtronicLawTrim base_trim(void) {
    GPUtronicLawTrim t;
    memset(&t, 0, sizeof t);
    t.on = 1;
    t.armed = 1;
    t.deadband = 0.08f;
    t.target_z = 1.5f;
    t.z = 1.45f;
    t.rate_ref = 150000.0f;
    t.floor_n = 2;
    t.num_sm = 82;
    t.n_ff = 56.0f;
    t.held_sms = 56;
    return t;
}

static void test_slow_trim(void) {
    GPUtronicLawTrim t = base_trim();
    t.on = 0;
    trim_feed(&t, 102000.0, 100, 0.01f);
    expect_int("trim off n", t.held_sms, 56);
    expect_int("trim off moved", t.moved, 0);
    expect_bits("trim off nff", t.n_ff, bits(56.0f));

    t = base_trim();
    trim_feed(&t, 102000.0, 40, 0.01f);
    expect_int("trim short n", t.held_sms, 56);
    expect_int("trim short moved", t.moved, 0);

    t = base_trim();
    trim_feed(&t, 100000.0, 100, 0.01f);
    expect_int("trim on target n", t.held_sms, 56);
    expect_int("trim on target moved", t.moved, 0);

    t = base_trim();
    trim_feed(&t, 102000.0, 100, 0.01f);
    expect_int("trim high n", t.held_sms, 55);
    expect_bits("trim high nff", t.n_ff, bits(55.0f));
    expect_int("trim high sms", t.trim_sms, -1);
    expect_int("trim high moved", t.moved, 1);

    t = base_trim();
    trim_feed(&t, 98000.0, 100, 0.01f);
    expect_int("trim low n", t.held_sms, 57);
    expect_bits("trim low nff", t.n_ff, bits(57.0f));
    expect_int("trim low sms", t.trim_sms, 1);

    t = base_trim();
    t.z = 1.60f; /* outside the 0.08 deadband */
    trim_feed(&t, 102000.0, 100, 0.01f);
    expect_int("trim outside db n", t.held_sms, 56);
    expect_int("trim outside db moved", t.moved, 0);

    t = base_trim();
    for (int k = 0; k < 5; k++)
        trim_feed(&t, 110000.0, 100, 0.01f);
    expect_int("trim past old cap n", t.held_sms, 51);
    expect_int("trim past old cap sms", t.trim_sms, -5);

    t = base_trim();
    for (int k = 0; k < 13; k++)
        trim_feed(&t, 110000.0, 100, 0.01f);
    expect_int("trim cap n", t.held_sms, 44);
    expect_int("trim cap sms", t.trim_sms, -12);

    t = base_trim();
    t.held_sms = 2;
    t.n_ff = 2.0f;
    trim_feed(&t, 110000.0, 100, 0.01f);
    expect_int("trim floor n", t.held_sms, 2);
    expect_int("trim floor moved", t.moved, 0);

    /* 7.5 Hz wave, mean on the target rate. One second must not trim. */
    t = base_trim();
    t.dt = 0.001f;
    for (int i = 0; i < 1000; i++) {
        double phase = 2.0 * 3.141592653589793 * 7.5 * (double)i * 0.001;
        double rate = 100000.0 * (1.0 + 0.04 * sin(phase));
        t.dpulse = (unsigned long long)(rate * 0.001 + 0.5);
        gputronic_law_slow_trim(&t);
        if (t.moved) {
            fprintf(stderr, "FAIL trim wave moved at tick %d\n", i);
            g_fail++;
            break;
        }
    }
    expect_int("trim wave n", t.held_sms, 56);

    /* After a trim, the deadband hold still freezes the integral. */
    GPUtronicLawPi s = base_pi();
    s.z = 1.45f;
    s.integral = 0.4f;
    s.held_sms = 55;
    s.n_ff = 55.0f;
    gputronic_law_pi_tick(&s, 1e-5f);
    expect_int("trim then db n", s.n_cmd, 55);
    expect_bits("trim then db i", s.integral, bits(0.4f));

    /* A 20 ms Z spike may move the count. When Z returns, the trim count
     * comes back at 1 SM per 4 ms. */
    t = base_trim();
    trim_feed(&t, 102000.0, 100, 0.01f);
    expect_int("trim spike start n", t.held_sms, 55);
    expect_int("trim spike quiet", t.quiet_sms, 55);
    t.z = 1.62f;
    t.held_sms = 57;
    t.dt = 0.001f;
    t.dpulse = 90;
    for (int i = 0; i < 20; i++)
        gputronic_law_slow_trim(&t);
    expect_int("trim spike outside n", t.held_sms, 57);
    expect_int("trim spike still quiet", t.quiet_sms, 55);
    t.z = 1.45f;
    gputronic_law_slow_trim(&t);
    expect_int("trim restore waits slew", t.held_sms, 57);
    for (int i = 0; i < 12; i++)
        gputronic_law_slow_trim(&t);
    expect_int("trim restore n", t.held_sms, 55);
    expect_bits("trim restore nff", t.n_ff, bits(55.0f));

    /* A miss that lasts 200 ms keeps the count the fast loop reached. */
    t = base_trim();
    trim_feed(&t, 102000.0, 100, 0.01f);
    t.z = 1.62f;
    t.held_sms = 57;
    t.dt = 0.001f;
    t.dpulse = 90;
    for (int i = 0; i < 250; i++)
        gputronic_law_slow_trim(&t);
    expect_int("trim long miss quiet", t.quiet_sms, 57);
    expect_int("trim long miss protect", t.protect, 0);
    t.z = 1.45f;
    for (int i = 0; i < 20; i++)
        gputronic_law_slow_trim(&t);
    expect_int("trim long miss n", t.held_sms, 57);
}

int main(void) {
    test_deadband_holds();
    test_smooth_deadband_p();
    test_slew_limits_and_winds_integral();
    test_positive_error_drops();
    test_negative_error_raises();
    test_integral_clamps();
    test_i_unwind_only_when_signs_oppose();
    test_anti_windup_holds_integral();
    test_iclamp_scaled();
    test_kalman_moves_toward_measurement();
    test_rate_window();
    test_empty_window_holds_rate();
    test_silence_hold_then_stop();
    test_plant_change();
    test_plant_return();
    test_admit_slope_and_side();
    test_fit_table();
    test_fit_saved_tables();
    test_slow_trim();
    if (g_fail) {
        fprintf(stderr, "host-check FAIL %d\n", g_fail);
        return 1;
    }
    printf("host-check PASS\n");
    return 0;
}
