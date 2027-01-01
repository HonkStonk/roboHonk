#include "motion.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "driver/gpio.h"
#include "driver/ledc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#define NEUTRAL_US 1500
#define PWM_PERIOD_US 20000
#define PWM_BITS 14
#define MAX_OFFSET_US 190
#define MAX_JOG_MS 120
#define MAX_DRIVE_OFFSET_US 260
#define MAX_DRIVE_RATE 450
#define DRIVE_LEASE_MIN_MS 80
#define DRIVE_LEASE_MAX_MS 320
#define DRIVE_COOLDOWN_US 90000
#define DRIVE_SPEED_SAMPLE_US 50000
#define DRIVE_STALL_US 600000
#define DRIVE_SLEW_US_PER_SEC 1250
#define MAX_TARGET_TICKS 100
#define COOLDOWN_US 350000
#define STALL_US 330000
#define ARM_US 1500000
#define SETTLE_US 140000
#define TARGET_TOLERANCE 6
#define OVERSHOOT_TOLERANCE 12
#define MOVE_TIMEOUT_US 1200000
#define POSITION_COAST_US 78000
#define SPEED_SAMPLE_US 20000

typedef struct {
    gpio_num_t a, b;
    uint8_t phase;
    uint32_t ticks;
    uint32_t invalid;
} encoder_t;

typedef struct {
    int channel;
    int motor_sign;
    int encoder_sign;
    int target;
    uint32_t start;
    int best;
    int speed_sample_ticks;
    int projected_coast;
    int measured_rate;
    int drive_effort;
    int64_t speed_sample_at;
    int64_t powered_at;
    int64_t last_progress;
    int64_t drive_update_at;
    int64_t settle_until;
    bool done;
} wheel_t;

static encoder_t encoders[] = {
    {.a = GPIO_NUM_7, .b = GPIO_NUM_8},
    {.a = GPIO_NUM_9, .b = GPIO_NUM_10},
};
static wheel_t wheels[2];
static const gpio_num_t motor_pins[] = {GPIO_NUM_4, GPIO_NUM_5};
static portMUX_TYPE encoder_lock = portMUX_INITIALIZER_UNLOCKED;
static SemaphoreHandle_t motion_lock;
static bool mapped;
static const char *state = "idle";
static const char *drive_fault;
static int64_t deadline, available_at;
static int pulse_us[] = {NEUTRAL_US, NEUTRAL_US};

typedef enum { IDLE, JOG, TARGET, DRIVE } motion_mode_t;
static motion_mode_t mode;

static int phase(const encoder_t *encoder)
{
    return (gpio_get_level(encoder->a) << 1) | gpio_get_level(encoder->b);
}

static void encoder_edge(void *arg)
{
    static const int8_t delta[] = {0, 1, -1, 0, -1, 0, 0, 1, 1, 0, 0, -1, 0, -1, 1, 0};
    encoder_t *encoder = arg;
    portENTER_CRITICAL_ISR(&encoder_lock);
    int current = phase(encoder);
    if ((encoder->phase ^ current) == 3) {
        ++encoder->invalid;
    }
    encoder->ticks += delta[encoder->phase * 4 + current];
    encoder->phase = current;
    portEXIT_CRITICAL_ISR(&encoder_lock);
}

static void read_encoders(encoder_t snapshot[2])
{
    portENTER_CRITICAL(&encoder_lock);
    snapshot[0] = encoders[0];
    snapshot[1] = encoders[1];
    portEXIT_CRITICAL(&encoder_lock);
}

static uint32_t pulse_duty(int us)
{
    return ((uint32_t)us * (1U << PWM_BITS) + PWM_PERIOD_US / 2) / PWM_PERIOD_US;
}

static void set_pulse(int channel, int offset)
{
    int us = NEUTRAL_US + offset;
    if (pulse_us[channel] != us) {
        // The motion mutex serializes both calls and all channel writes.
        ESP_ERROR_CHECK(ledc_set_duty(LEDC_LOW_SPEED_MODE, channel, pulse_duty(us)));
        ESP_ERROR_CHECK(ledc_update_duty(LEDC_LOW_SPEED_MODE, channel));
        pulse_us[channel] = us;
    }
}

static void stop_motion(const char *reason, int64_t now)
{
    set_pulse(0, 0);
    set_pulse(1, 0);
    if (mode != IDLE) {
        available_at = now + (mode == DRIVE ? DRIVE_COOLDOWN_US : COOLDOWN_US);
    }
    wheels[0].measured_rate = wheels[1].measured_rate = 0;
    mode = IDLE;
    state = reason;
}

static int wheel_feedforward(int wheel, int direction)
{
    // Floor tests at 120 ms showed that the right wheel needs more effort forward.
    static const int offsets[2][2] = {{130, 130}, {125, 185}};
    return offsets[wheel][direction > 0];
}

static void update_drive(int64_t now)
{
    encoder_t snapshot[2];
    int progress[2];
    read_encoders(snapshot);
    for (int i = 0; i < 2; ++i) {
        const wheel_t *wheel = &wheels[i];
        int direction = wheel->target > 0 ? 1 : -1;
        progress[i] = (int32_t)(snapshot[i].ticks - wheel->start) * wheel->encoder_sign * direction;
    }
    for (int i = 0; i < 2; ++i) {
        wheel_t *wheel = &wheels[i];
        int direction = wheel->target > 0 ? 1 : -1;
        if (progress[i] < wheel->best - 8) {
            drive_fault = i == 0 ? "left_direction" : "right_direction";
            stop_motion(drive_fault, now);
            return;
        }
        if (progress[i] > wheel->best) {
            wheel->best = progress[i];
            wheel->last_progress = now;
        }
        if (now - wheel->last_progress >= DRIVE_STALL_US) {
            drive_fault = i == 0 ? "left_stall" : "right_stall";
            stop_motion(drive_fault, now);
            return;
        }
        int64_t elapsed = now - wheel->speed_sample_at;
        int64_t effort_elapsed = now - wheel->drive_update_at;
        if (effort_elapsed < PWM_PERIOD_US) {
            continue;
        }
        wheel->drive_update_at = now;
        if (elapsed >= DRIVE_SPEED_SAMPLE_US) {
            int instant = (int)((int64_t)(progress[i] - wheel->speed_sample_ticks) * 1000000 / elapsed);
            wheel->measured_rate = (wheel->measured_rate + instant) / 2;
            wheel->speed_sample_at = now;
            wheel->speed_sample_ticks = progress[i];
        }

        int rate = abs(wheel->target);
        int effort = wheel_feedforward(i, direction);
        if (wheel->best > 6 && now - wheel->last_progress < 100000) {
            // Moving wheels need less effort than wheels starting from rest.
            static const int reductions[2][2] = {{18, 12}, {8, 35}};
            effort -= reductions[i][direction > 0];
        }
        int balance = 0;
        if (rate == abs(wheels[1 - i].target)) {
            balance = (progress[1 - i] - progress[i]) / 2;
            if (balance > 38) balance = 38;
            if (balance < -38) balance = -38;
        }
        int64_t no_progress = now - wheel->last_progress;
        int assist = no_progress > 120000 ? (int)((no_progress - 120000) / 2800) : 0;
        int offset = effort + (rate - 300) / 8 + (rate - wheel->measured_rate) / 7 + balance + assist;
        int max_offset = rate > 360 || assist ? MAX_DRIVE_OFFSET_US : 210;
        if (offset > max_offset) offset = max_offset;
        if (offset < 75) offset = 75;
        // Limit the rise to one frame's worth of effort even after a late callback.
        int ramp_limit = wheel->drive_effort + DRIVE_SLEW_US_PER_SEC * PWM_PERIOD_US / 1000000;
        wheel->drive_effort = offset < ramp_limit ? offset : ramp_limit;
        set_pulse(wheel->channel, direction * wheel->motor_sign * wheel->drive_effort);
    }
}

static void update_motion(void *arg)
{
    xSemaphoreTake(motion_lock, portMAX_DELAY);
    int64_t now = esp_timer_get_time();
    if (mode == DRIVE) {
        if (now >= deadline) {
            stop_motion("drive_expired", now);
        } else {
            update_drive(now);
        }
    } else if (mode == JOG && now >= deadline) {
        stop_motion("jog_done", now);
    } else if (mode == TARGET && now >= deadline) {
        stop_motion("timeout", now);
    } else if (mode == TARGET) {
        encoder_t snapshot[2];
        read_encoders(snapshot);
        for (int i = 0; i < 2; ++i) {
            wheel_t *wheel = &wheels[i];
            if (wheel->done) {
                continue;
            }
            int direction = wheel->target > 0 ? 1 : -1;
            int64_t progress = (int64_t)(int32_t)(snapshot[i].ticks - wheel->start)
                               * wheel->encoder_sign * direction;
            if (progress < -3) {
                stop_motion(i == 0 ? "left_direction" : "right_direction", now);
                break;
            }
            int64_t remaining = abs(wheel->target) - progress;
            if (remaining < -OVERSHOOT_TOLERANCE) {
                stop_motion("position_error", now);
                break;
            }
            if (wheel->settle_until) {
                if (now < wheel->settle_until) {
                    continue;
                }
                wheel->settle_until = 0;
                if (remaining <= TARGET_TOLERANCE) {
                    wheel->done = true;
                    continue;
                }
                wheel->best = (int)progress;
                wheel->speed_sample_ticks = (int)progress;
                wheel->speed_sample_at = wheel->powered_at = wheel->last_progress = now;
                wheel->projected_coast = 0;
            }

            // Estimate travel while a neutral frame takes effect and the wheel coasts.
            if (now - wheel->speed_sample_at >= SPEED_SAMPLE_US) {
                int64_t projected = (progress - wheel->speed_sample_ticks) * POSITION_COAST_US
                                    / (now - wheel->speed_sample_at);
                wheel->projected_coast = projected > 0 ? (int)projected : 0;
                wheel->speed_sample_ticks = (int)progress;
                wheel->speed_sample_at = now;
            }
            if (progress > 0 && (remaining <= TARGET_TOLERANCE
                                 || remaining <= wheel->projected_coast)) {
                wheel->settle_until = now + SETTLE_US;
                set_pulse(wheel->channel, 0);
                continue;
            }
            if (progress > wheel->best) {
                wheel->best = (int)progress;
                wheel->last_progress = now;
            }
            if (now - wheel->last_progress > STALL_US) {
                stop_motion(i == 0 ? "left_stall" : "right_stall", now);
                break;
            }
            // Raise effort through the driver's dead band only while progress is slow.
            int floor = wheel_feedforward(i, direction);
            int offset = floor + (remaining > 22 ? 12 : (int)remaining / 2);
            offset += (int)((now - wheel->last_progress) / 5500);
            if (offset > 210) {
                offset = 210;
            }
            int ramp = floor - 18 + (int)((now - wheel->powered_at) / 1700);
            if (ramp < offset) {
                offset = ramp;
            }
            set_pulse(wheel->channel, direction * wheel->motor_sign * offset);
        }
        if (mode == TARGET) {
            if (wheels[0].done && wheels[1].done) {
                stop_motion("reached", now);
            } else {
                state = (pulse_us[0] == NEUTRAL_US && pulse_us[1] == NEUTRAL_US)
                        ? "settling" : "moving";
            }
        }
    }
    xSemaphoreGive(motion_lock);
}

int motion_command(const char *line, char *response, size_t size)
{
    char id[17], extra;
    int pin, offset, duration, left, right, lm, rm, le, re, renew;
    const char *error = NULL;
    int length = 0;
    xSemaphoreTake(motion_lock, portMAX_DELAY);
    int64_t now = esp_timer_get_time();

    if (sscanf(line, "MOTION %16[0-9a-f] %c", id, &extra) == 1) {
        encoder_t snapshot[2];
        read_encoders(snapshot);
        length = snprintf(response, size,
                          "MOTION %s %" PRId32 " %" PRId32 " %" PRIu32 " %" PRIu32
                          " %d %d %d %s\n",
                          id, (int32_t)snapshot[0].ticks, (int32_t)snapshot[1].ticks,
                          snapshot[0].invalid, snapshot[1].invalid,
                          pulse_us[0], pulse_us[1], mapped, state);
    } else if (sscanf(line, "STOP %16[0-9a-f] %c", id, &extra) == 1) {
        stop_motion("stopped", now);
        drive_fault = NULL;
        length = snprintf(response, size, "ACCEPTED %s\n", id);
    } else if (sscanf(line, "JOG %16[0-9a-f] %2d %4d %3d %c",
                      id, &pin, &offset, &duration, &extra) == 4) {
        if (pin < 4 || pin > 5 || offset < -MAX_OFFSET_US || offset > MAX_OFFSET_US
            || offset == 0 || duration < 40 || duration > MAX_JOG_MS) {
            error = "bounds";
        } else if (mode != IDLE || now < available_at) {
            error = "busy";
        } else {
            mode = JOG;
            state = "jog";
            deadline = now + duration * 1000;
            set_pulse(pin - 4, offset);
            length = snprintf(response, size, "ACCEPTED %s\n", id);
        }
    } else if (sscanf(line, "MAP %16[0-9a-f] %2d %2d %2d %2d %2d %c",
                      id, &pin, &lm, &rm, &le, &re, &extra) == 6) {
        if ((pin != 4 && pin != 5) || abs(lm) != 1 || abs(rm) != 1
            || abs(le) != 1 || abs(re) != 1) {
            error = "bounds";
        } else if (mode != IDLE) {
            error = "busy";
        } else {
            wheels[0] = (wheel_t){.channel = pin - 4, .motor_sign = lm, .encoder_sign = le};
            wheels[1] = (wheel_t){.channel = 5 - pin, .motor_sign = rm, .encoder_sign = re};
            mapped = true;
            length = snprintf(response, size, "ACCEPTED %s\n", id);
        }
    } else if (sscanf(line, "DRIVE %16[0-9a-f] %4d %4d %3d %1d %c",
                      id, &left, &right, &duration, &renew, &extra) == 5) {
        if (!mapped) {
            error = "uncalibrated";
        } else if (drive_fault) {
            error = drive_fault;
        } else if (renew && mode != DRIVE) {
            error = "expired";
        } else if (!left || !right || abs(left) > MAX_DRIVE_RATE || abs(right) > MAX_DRIVE_RATE
                   || duration < DRIVE_LEASE_MIN_MS || duration > DRIVE_LEASE_MAX_MS || renew > 1) {
            error = "bounds";
        } else if (mode == DRIVE && ((left > 0) != (wheels[0].target > 0)
                                    || (right > 0) != (wheels[1].target > 0))) {
            stop_motion("stopped", now);
            error = "busy";
        } else if (mode != DRIVE && (mode != IDLE || now < available_at)) {
            error = "busy";
        } else {
            if (mode == IDLE) {
                encoder_t snapshot[2];
                read_encoders(snapshot);
                for (int i = 0; i < 2; ++i) {
                    wheels[i].start = snapshot[i].ticks;
                    wheels[i].best = wheels[i].speed_sample_ticks = wheels[i].measured_rate = 0;
                    wheels[i].drive_effort = 0;
                    wheels[i].drive_update_at = now - PWM_PERIOD_US;
                    wheels[i].last_progress = now;
                    wheels[i].speed_sample_at = now - DRIVE_SPEED_SAMPLE_US;
                }
            }
            wheels[0].target = left;
            wheels[1].target = right;
            deadline = now + duration * 1000;
            state = "driving";
            mode = DRIVE;
            length = snprintf(response, size, "ACCEPTED %s\n", id);
        }
    } else if (sscanf(line, "MOVE %16[0-9a-f] %4d %4d %c", id, &left, &right, &extra) == 3) {
        if (abs(left) > MAX_TARGET_TICKS || abs(right) > MAX_TARGET_TICKS || (!left && !right)) {
            error = "bounds";
        } else if (!mapped) {
            error = "uncalibrated";
        } else if (mode != IDLE || now < available_at) {
            error = "busy";
        } else {
            encoder_t snapshot[2];
            read_encoders(snapshot);
            for (int i = 0; i < 2; ++i) {
                wheels[i].start = snapshot[i].ticks;
                wheels[i].target = i == 0 ? left : right;
                wheels[i].done = wheels[i].target == 0;
                wheels[i].best = 0;
                wheels[i].speed_sample_ticks = 0;
                wheels[i].projected_coast = 0;
                wheels[i].settle_until = 0;
                wheels[i].speed_sample_at = wheels[i].powered_at = wheels[i].last_progress = now;
            }
            deadline = now + MOVE_TIMEOUT_US;
            state = "moving";
            mode = TARGET;
            length = snprintf(response, size, "ACCEPTED %s\n", id);
        }
    }
    if (error) {
        length = snprintf(response, size, "ERROR %s %s\n", id, error);
    }
    xSemaphoreGive(motion_lock);
    return length;
}

void motion_init(void)
{
    motion_lock = xSemaphoreCreateMutex();
    ESP_ERROR_CHECK(motion_lock ? ESP_OK : ESP_ERR_NO_MEM);

    const ledc_timer_config_t timer = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .duty_resolution = LEDC_TIMER_14_BIT,
        .timer_num = LEDC_TIMER_0,
        .freq_hz = 50,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    ESP_ERROR_CHECK(ledc_timer_config(&timer));
    for (int i = 0; i < 2; ++i) {
        const ledc_channel_config_t channel = {
            .gpio_num = motor_pins[i],
            .speed_mode = LEDC_LOW_SPEED_MODE,
            .channel = i,
            .timer_sel = LEDC_TIMER_0,
            .duty = pulse_duty(NEUTRAL_US),
        };
        ESP_ERROR_CHECK(ledc_channel_config(&channel));
    }

    ESP_ERROR_CHECK(gpio_install_isr_service(0));
    for (int i = 0; i < 2; ++i) {
        encoder_t *e = &encoders[i];
        const gpio_config_t input = {
            .pin_bit_mask = (1ULL << e->a) | (1ULL << e->b),
            .mode = GPIO_MODE_INPUT,
            .pull_up_en = GPIO_PULLUP_ENABLE,
            .intr_type = GPIO_INTR_DISABLE,
        };
        ESP_ERROR_CHECK(gpio_config(&input));
        e->phase = phase(e);
        ESP_ERROR_CHECK(gpio_isr_handler_add(e->a, encoder_edge, e));
        ESP_ERROR_CHECK(gpio_isr_handler_add(e->b, encoder_edge, e));
        ESP_ERROR_CHECK(gpio_set_intr_type(e->a, GPIO_INTR_ANYEDGE));
        ESP_ERROR_CHECK(gpio_set_intr_type(e->b, GPIO_INTR_ANYEDGE));
    }

    available_at = esp_timer_get_time() + ARM_US;
    const esp_timer_create_args_t update = {
        .callback = update_motion,
        .name = "motion",
        .skip_unhandled_events = true,
    };
    esp_timer_handle_t controller;
    ESP_ERROR_CHECK(esp_timer_create(&update, &controller));
    ESP_ERROR_CHECK(esp_timer_start_periodic(controller, 5000));
}
