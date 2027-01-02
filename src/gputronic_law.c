#include "gputronic_law.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

void gputronic_law_kalman_update(GPUtronicLawKalman* k, float z_meas, float dt) {
    /* Constant-velocity model on [Z, dZ/dt].
     * P_pred is the explicit F P F^T + Q expansion. Do not replace with P[i]+=Q. */
    float z_pred = k->z_hat + k->dzdt_hat * dt;
    float dz_pred = k->dzdt_hat;

    const float Q = 0.0008f;
    const float R = 0.018f;

    float p00 = k->P[0][0] + 2.0f * dt * k->P[0][1] + dt * dt * k->P[1][1] + Q;
    float p01 = k->P[0][1] + dt * k->P[1][1];
    float p10 = k->P[1][0] + dt * k->P[1][1];
    float p11 = k->P[1][1] + Q;

    float y = z_meas - z_pred;
    float S = p00 + R;
    float K0 = p00 / S;
    float K1 = p10 / S;

    k->z_hat = z_pred + K0 * y;
    k->dzdt_hat = dz_pred + K1 * y;

    k->P[0][0] = (1.0f - K0) * p00;
    k->P[0][1] = (1.0f - K0) * p01;
    k->P[1][0] = p10 - K1 * p00;
    k->P[1][1] = p11 - K1 * p01;
}

int gputronic_law_iclamp_sms_env(float* sms_out) {
    const char* ev = getenv("GPUTRONIC_ICLAMP_SMS");
    if (!ev || !*ev) return 0;
    float sms = (float)atof(ev);
    if (sms <= 0.0f) return 0;
    if (sms_out) *sms_out = sms;
    return 1;
}

float gputronic_law_iclamp(float ki, float sms_per_u, int num_sm,
                           float integral_clamp, int sms_override_valid,
                           float sms_override) {
    float denom = ki * sms_per_u;
    if (sms_override_valid)
        return (denom > 1e-6f) ? sms_override / denom : 1.0f;
    if (integral_clamp > 0.0f) return integral_clamp;
    return (denom > 1e-6f && num_sm > 0)
               ? GPUTRONIC_LAW_INTEGRAL_SMS_FRAC * (float)num_sm / denom
               : 1.0f;
}

/* Integral step. i_unwind of 0 or 1 keeps error * dt. A value above 1 scales
 * that step only while error and integral have opposite signs, so leftover
 * integral that fights the current error unwinds faster. The scaled step
 * is not allowed to cross zero if the unscaled step would have stayed on
 * the same side. */
static float law_integral_next(const GPUtronicLawPi* s, float error, float dt) {
    float inc = error * dt;
    if (s->i_unwind > 1.0f && error * s->integral < 0.0f) {
        float plain = s->integral + inc;
        float scaled = s->integral + inc * s->i_unwind;
        if ((s->integral > 0.0f && plain > 0.0f && scaled < 0.0f) ||
            (s->integral < 0.0f && plain < 0.0f && scaled > 0.0f))
            return 0.0f;
        return scaled;
    }
    return s->integral + inc;
}

void gputronic_law_pi_tick(GPUtronicLawPi* s, float dt) {
    float error = s->target_z - s->z;
    int N = s->num_sm;
    int floor_n = s->sm_floor;
    int n_cmd = s->held_sms;
    if (n_cmd < floor_n || n_cmd > N) n_cmd = N;
    float i_before = s->integral;
    int slew_on = s->slew_sms > 0 && s->slew_s > 0.0f;
    s->st_ticks++;
    /* Credit refills on every PI tick, including a deadband hold, and is
     * capped at one step so idle time cannot bank a multi-SM jump. */
    if (slew_on) {
        if (dt > 0.0f)
            s->slew_credit += (float)s->slew_sms * dt / s->slew_s;
        if (s->slew_credit > (float)s->slew_sms)
            s->slew_credit = (float)s->slew_sms;
        if (s->slew_credit < 0.0f) s->slew_credit = 0.0f;
    }
    if (fabsf(error) < s->deadband) s->st_db_skip++;
    if (fabsf(error) >= s->deadband) {
        /* Smooth deadband: P is 0 at the edge and ramps outside it.
         * The integral still uses the raw error. A 10 us tick cannot
         * turn that integral step into a multi-SM jump. */
        float err_p = error;
        if (s->smooth_db)
            err_p = (error > 0.0f) ? (error - s->deadband) : (error + s->deadband);
        float u_p = s->kp * err_p - s->kd * s->dzdt_hat;
        s->last_p_term = u_p;
        float i_new = law_integral_next(s, error, dt);
        if (i_new > s->iclamp) i_new = s->iclamp;
        if (i_new < -s->iclamp) i_new = -s->iclamp;
        float n_try = s->n_ff - (u_p + s->ki * i_new) * s->sms_per_u;
        int saturated = (n_try < (float)floor_n && error > 0.0f) ||
                        (n_try > (float)N && error < 0.0f);
        if (!saturated) s->integral = i_new;
        float u = u_p + s->ki * s->integral;
        float nf = s->n_ff - u * s->sms_per_u;
        n_cmd = (int)floorf(nf + 0.5f);
        if (slew_on) {
            int held = s->held_sms;
            if (held < floor_n || held > N) held = N;
            int want = n_cmd < floor_n ? floor_n : (n_cmd > N ? N : n_cmd);
            int allow = (int)floorf(s->slew_credit);
            int delta = want - held;
            if (delta > allow) delta = allow;
            if (delta < -allow) delta = -allow;
            n_cmd = held + delta;
            if (delta != 0) s->slew_credit -= (float)(delta < 0 ? -delta : delta);
            /* Slew is a rate limit, not a rail. The integral already
             * stayed put when the trial count sat past the floor or the
             * launch in the error's direction. An intermediate count
             * still winds. */
        }
    }
    int i_changed = fabsf(s->integral - i_before) > 1e-6f;
    if (i_changed) s->st_int_upd++;
    if (s->iclamp > 0.0f && fabsf(s->integral) >= 0.999f * s->iclamp) s->st_rail++;
    int nc = n_cmd < floor_n ? floor_n : (n_cmd > N ? N : n_cmd);
    if (nc != s->held_sms) {
        s->st_moves++;
        if (!i_changed) s->st_p_only++;
    }
    s->n_cmd = n_cmd;
    s->error = error;
}

void gputronic_law_fit_table(GPUtronicLawFit* f) {
    const int N = f->num_sm;
    const float tz = f->target_z;
    float zs[9];
    double rs[9];
    int ns[9];
    int m = 0;
    ns[m] = N;
    zs[m] = 1.0f;
    rs[m] = f->rate_ref;
    m++;
    for (int i = 0; i < f->n_probe && m < 9; i++) {
        if (f->rates[i] < 1.0) continue;
        ns[m] = f->probe_n[i];
        rs[m] = f->rates[i];
        zs[m] = (float)(f->rate_ref / f->rates[i]);
        printf("[CAL] %s table n=%3d rate=%.1f Z=%.3f\n", f->label, ns[m], f->rates[i], zs[m]);
        m++;
    }
    float n_ff = (float)N, g = 0.0f;
    int found = 0;
    for (int i = 0; i + 1 < m; i++) {
        float za = zs[i], zb = zs[i + 1];
        if ((tz >= za && tz <= zb) || (tz <= za && tz >= zb)) {
            float span = zb - za;
            float frac = (fabsf(span) > 1e-6f) ? (tz - za) / span : 0.0f;
            n_ff = (float)ns[i] + frac * (float)(ns[i + 1] - ns[i]);
            g = span / (float)(ns[i] - ns[i + 1]);
            found = 1;
            break;
        }
    }
    if (!found) {
        n_ff = (tz <= zs[0]) ? (float)N : (float)ns[m - 1];
        g = (m > 1) ? (zs[m - 1] - zs[0]) / (float)(ns[0] - ns[m - 1]) : 0.0f;
    }
    /* Test path. The compiled slope stays the Z slope above. Only the
     * starting count moves, to the SM count whose table rate equals
     * rate_ref / target_z. */
    if (f->cal_rate) {
        double target_rate = (tz > 1e-6f) ? f->rate_ref / (double)tz : 0.0;
        int rfound = 0;
        float n_rate = n_ff;
        for (int i = 0; i + 1 < m; i++) {
            double ra = rs[i], rb = rs[i + 1];
            if ((target_rate >= ra && target_rate <= rb) || (target_rate <= ra && target_rate >= rb)) {
                double span = rb - ra;
                double frac = (fabs(span) > 1e-6) ? (target_rate - ra) / span : 0.0;
                n_rate = (float)ns[i] + (float)frac * (float)(ns[i + 1] - ns[i]);
                rfound = 1;
                break;
            }
        }
        if (!rfound)
            n_rate = (target_rate >= rs[0]) ? (float)N : (float)ns[m - 1];
        printf("[CAL] %s cal_rate target rate=%.1f → n_ff=%.1f (Z fit was %.1f)\n",
               f->label, target_rate, n_rate, n_ff);
        n_ff = n_rate;
        found = rfound;
    }
    if (g < 1e-3f) g = 1e-3f;
    float spu = 1.0f / g;
    if (spu > (float)N) spu = (float)N;
    f->n_ff = n_ff;
    f->sms_per_u = spu;
    printf("[CAL] %s target Z=%.2f → n_ff=%.1f dZ/dn=%.4f sms_per_u=%.1f%s\n",
           f->label, tz, n_ff, g, spu, found ? "" : " (target outside table)");
}

static void trim_clear_protect(GPUtronicLawTrim* t) {
    t->protect = 0;
    t->out_s = 0.0;
    t->slew_credit = 0.0f;
}

/* Walk held_sms back to the quiet count at the compiled slew. */
static void trim_restore_step(GPUtronicLawTrim* t) {
    if (t->held_sms == t->quiet_sms) {
        t->slew_credit = 0.0f;
        return;
    }
    int slew_sms = t->slew_sms > 0 ? t->slew_sms : 1;
    float slew_s = t->slew_s > 0.0f ? t->slew_s : 0.004f;
    if (t->dt > 0.0f)
        t->slew_credit += (float)slew_sms * t->dt / slew_s;
    if (t->slew_credit > (float)slew_sms)
        t->slew_credit = (float)slew_sms;
    if (t->slew_credit < 0.0f)
        t->slew_credit = 0.0f;
    int allow = (int)floorf(t->slew_credit);
    if (allow < 1) return;
    int delta = t->quiet_sms - t->held_sms;
    if (delta > allow) delta = allow;
    if (delta < -allow) delta = -allow;
    if (delta == 0) return;
    int next = t->held_sms + delta;
    if (next < t->floor_n) next = t->floor_n;
    if (next > t->num_sm) next = t->num_sm;
    if (next == t->held_sms) return;
    int applied = next - t->held_sms;
    t->held_sms = next;
    t->slew_credit -= (float)(applied < 0 ? -applied : applied);
    t->restored = 1;
}

void gputronic_law_slow_trim(GPUtronicLawTrim* t) {
    t->moved = 0;
    t->restored = 0;
    if (!t->on || !t->armed) {
        t->win_pulses = 0;
        t->win_dt = 0.0;
        trim_clear_protect(t);
        return;
    }
    if (t->dt > 0.0f) {
        t->win_pulses += t->dpulse;
        t->win_dt += (double)t->dt;
    }

    /* A trim is kept through a short Z spike. The PI still owns a miss
     * that lasts hold_s, so a load step is not pulled back. */
    if (t->protect) {
        double hold_s = t->hold_s > 0.0 ? t->hold_s : 0.200;
        if (fabsf(t->target_z - t->z) >= t->deadband) {
            if (t->dt > 0.0f) t->out_s += (double)t->dt;
            t->slew_credit = 0.0f;
            if (t->out_s >= hold_s) {
                t->quiet_sms = t->held_sms;
                trim_clear_protect(t);
            }
        } else {
            t->out_s = 0.0;
            trim_restore_step(t);
        }
    }

    double win_s = t->win_s > 0.0 ? t->win_s : 1.0;
    /* Float dt does not sum to an exact second. Close within 0.1 ms. */
    if (t->win_dt + 1e-4 < win_s) return;

    double rate = t->win_pulses / t->win_dt;
    t->last_rate = (float)rate;
    t->win_pulses = 0;
    t->win_dt = 0.0;

    if (t->rate_ref <= 1.0f || t->target_z <= 1e-6f || rate <= 1.0) return;
    /* Fast loop owns the count while Z is outside the per-tick deadband. */
    if (fabsf(t->target_z - t->z) >= t->deadband) return;
    /* Finish a restore before the next 1 SM trim, so the step starts from
     * the quiet count rather than from a count the spike left behind. */
    if (t->protect && t->held_sms != t->quiet_sms) return;

    float band = t->band > 0.0f ? t->band : 0.005f;
    int max_sms = t->max_sms > 0 ? t->max_sms : 12;
    double target = (double)t->rate_ref / (double)t->target_z;
    double err = (rate - target) / target;
    int delta = 0;
    if (err > (double)band) delta = -1;
    else if (err < -(double)band) delta = 1;
    if (delta == 0) return;

    int next_trim = t->trim_sms + delta;
    if (next_trim > max_sms || next_trim < -max_sms) return;
    int base_n = t->protect ? t->quiet_sms : t->held_sms;
    int next_n = base_n + delta;
    if (next_n < t->floor_n || next_n > t->num_sm) return;

    float next_ff = t->n_ff + (float)delta;
    if (next_ff < (float)t->floor_n) next_ff = (float)t->floor_n;
    if (next_ff > (float)t->num_sm) next_ff = (float)t->num_sm;
    t->held_sms = next_n;
    t->n_ff = next_ff;
    t->trim_sms = next_trim;
    t->moved = 1;
    t->quiet_sms = next_n;
    t->protect = 1;
    t->out_s = 0.0;
    t->slew_credit = 0.0f;
}

int gputronic_law_rate_tick(GPUtronicLawRate* r, float dt,
                            unsigned long long dpulse,
                            unsigned long long dpulse_t) {
    r->win_pulses_t += dpulse_t;
    r->win_pulses += dpulse;
    r->win_dt += (double)dt;
    if (r->win_dt >= r->win_s) {
        float inst_rate = (float)((double)r->win_pulses / r->win_dt);
        float inst_t = (float)((double)r->win_pulses_t / r->win_dt);
        unsigned long long win_t = r->win_pulses_t;
        r->last_win_pulses = r->win_pulses;
        r->win_pulses = 0;
        r->win_pulses_t = 0;
        r->win_dt = 0.0;
        /* An empty window is not a rate of zero. Leave the average where it is. */
        if (r->last_win_pulses > 0ULL) {
            if (r->rate_ema <= 1.0f)
                r->rate_ema = inst_rate;
            else
                r->rate_ema = 0.70f * r->rate_ema + 0.30f * inst_rate;
        }
        if (win_t > 0ULL) {
            if (r->rate_ema_t <= 1.0f)
                r->rate_ema_t = inst_t;
            else
                r->rate_ema_t = 0.70f * r->rate_ema_t + 0.30f * inst_t;
        }
        return 1;
    }
    return 0;
}

void gputronic_law_silence(GPUtronicLawSilence* s) {
    double hold_after = s->hold_after_s > 0.0 ? s->hold_after_s : 0.002;
    double release_after = s->silence_after_s > 0.0 ? s->silence_after_s : 0.040;
    if (s->pulsed) {
        if (s->gap_s > s->gap_tail_s) s->gap_tail_s = s->gap_s;
        s->run_pi = 1;
        s->n_cmd = s->held_sms;
        s->state = 0;
        return;
    }
    /* The learned gap delays release. It does not delay the hold: a host
     * stall can lengthen the observed gap, and waiting for that longer gap
     * would let the PI move before a pause is seen. */
    if (s->gap_tail_s + (s->hold_after_s > 0.0 ? s->hold_after_s : 0.002) > release_after)
        release_after = s->gap_tail_s + (s->hold_after_s > 0.0 ? s->hold_after_s : 0.002);
    /* No pulse on this tick: the PI does not run, even before the hold
     * threshold. A late tick with no pulses must not move the count. */
    s->run_pi = 0;
    s->n_cmd = s->held_sms;
    if (s->gap_s <= hold_after) {
        s->state = 0;
        return;
    }
    if (s->gap_s > release_after) {
        s->n_cmd = s->num_sm;
        s->integral = 0.0f;
        s->state = 2;
        return;
    }
    s->n_cmd = s->held_sms;
    s->state = 1;
}

void gputronic_law_plant(GPUtronicLawPlant* p) {
    double need = p->plant_after_s > 0.0 ? p->plant_after_s : 0.25;
    double settle = p->settle_s > 0.0 ? p->settle_s : 4.0;
    double off_need = p->off_after_s > 0.0 ? p->off_after_s : 1.0;
    float band = p->z_band > 0.0f ? p->z_band : 0.40f;
    int collapsed = p->pulsing && p->silence_state == 0 && p->at_launch
                    && p->rate_ema > 1.0f && p->rate_ref > 1.0f
                    && p->rate_ema * 4.0f < p->rate_ref;
    int watching;
    int off;
    p->change = 0;
    p->reason = 0;
    if (!collapsed) {
        p->low_s = 0.0;
    } else {
        if (p->dt > 0.0) p->low_s += p->dt;
        if (p->low_s >= need) {
            p->change = 1;
            p->reason = 1;
        }
    }
    /* The collapse rule needs the launch. A milder slowdown leaves the
     * count short of the launch, and a speed-up lowers the count, so both
     * miss that rule. After the settle, a Z that stays off the request is
     * the same plant change in either direction. */
    watching = p->pulsing && p->silence_state == 0
               && p->rate_ema > 1.0f && p->rate_ref > 1.0f
               && p->target_z > 0.0f && p->watch_s >= settle;
    off = watching && fabsf(p->z - p->target_z) > band;
    if (!off) {
        p->off_s = 0.0;
    } else if (p->dt > 0.0) {
        p->off_s += p->dt;
    }
    if (!p->change && off && p->off_s >= off_need) {
        p->change = 1;
        p->reason = 2;
    }
    /* After a recalibration the 0.40 band can miss a stranded reference:
     * Z sits inside that band, the integral is on the rail, and the count
     * cannot reach the request. The return check is off unless asked. */
    if (!p->return_on || !p->saw_change || !watching) {
        p->return_s = 0.0;
        p->return_sign = 0;
        return;
    }
    {
        float rband = p->return_band > 0.0f ? p->return_band : 0.08f;
        double rneed = p->return_after_s > 0.0 ? p->return_after_s : 1.0;
        float err = p->z - p->target_z;
        int sign = 0;
        int on_rail = p->iclamp > 0.0f && fabsf(p->integral) >= p->iclamp * 0.999f;
        if (err > rband) sign = 1;
        else if (err < -rband) sign = -1;
        if (sign == 0 || !on_rail) {
            p->return_s = 0.0;
            p->return_sign = 0;
            return;
        }
        if (p->return_sign != sign) {
            p->return_s = 0.0;
            p->return_sign = sign;
        }
        if (p->dt > 0.0) p->return_s += p->dt;
        if (!p->change && p->return_s >= rneed) {
            p->change = 1;
            p->reason = 3;
        }
    }
}

void gputronic_law_admit(GPUtronicLawAdmit* a) {
    a->admit = 0;
    if (a->counts < 2) return;
    if (!a->scatter_measured) return;
    if (!(a->scatter >= 0.0) || !isfinite(a->scatter)) return;
    if (!(a->rate_low > 0.0) || !isfinite(a->rate_low) || !isfinite(a->rate_full)) return;
    if (!(a->rate_full - a->rate_low > a->scatter)) return;
    if (a->side_checked) {
        unsigned long long gap = (a->side > a->pulses) ? (a->side - a->pulses)
                                                       : (a->pulses - a->side);
        if (gap > a->residue) return;
    }
    a->admit = 1;
}
