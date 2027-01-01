#include "servo_bus.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/uart.h"

#define SERVO_UART UART_NUM_1
#define SERVO_DATA GPIO_NUM_11
#define SERVO_BAUD 1000000
#define SERVO_PHASE 0x12
#define SERVO_PHASE_FINE_SPEED (1U << 2)
#define SERVO_PHASE_ZERO_IS_MAX (1U << 3)
#define SERVO_MODE 0x21
#define SERVO_POSITION 0x38
#define SERVO_ACCELERATION 0x29
#define SERVO_MAX_POSITION 4095
#define SERVO_MAX_NUDGE 24
#define SERVO_MAX_MOVE 2048
#define SERVO_NUDGE_SPEED 100
#define SERVO_MAX_SPEED 900
#define SERVO_FULL_SPEED_FALLBACK 3600
#define SERVO_DATA_LEN 15

static bool initialized;

static esp_err_t open_bus(void)
{
    const uart_config_t config = {
        .baud_rate = SERVO_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    esp_err_t error = uart_param_config(SERVO_UART, &config);
    if (error == ESP_OK) {
        error = uart_driver_install(SERVO_UART, 256, 0, 0, NULL, 0);
    }
    if (error != ESP_OK) {
        return error;
    }

    // Both UART signals use one pad. An idle/high TX bit releases the bus.
    error = gpio_set_level(SERVO_DATA, 1);
    if (error == ESP_OK) {
        error = gpio_set_direction(SERVO_DATA, GPIO_MODE_INPUT_OUTPUT_OD);
    }
    if (error == ESP_OK) {
        error = gpio_set_pull_mode(SERVO_DATA, GPIO_PULLUP_ONLY);
    }
    if (error == ESP_OK) {
        // Route UART last because gpio_set_direction resets the output matrix.
        error = uart_set_pin(SERVO_UART, SERVO_DATA, SERVO_DATA,
                             UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    }
    if (error != ESP_OK) {
        uart_driver_delete(SERVO_UART);
        gpio_reset_pin(SERVO_DATA);
    }
    return error;
}

static uint8_t checksum(const uint8_t *bytes, size_t size)
{
    uint8_t sum = 0;
    for (size_t i = 0; i < size; ++i) {
        sum += bytes[i];
    }
    return (uint8_t)~sum;
}

typedef struct {
    int status;
    int received;
    bool has_data;
    uint8_t data[SERVO_DATA_LEN];
} servo_reply_t;

static const uint8_t *reply_from(const uint8_t *bytes, size_t count, unsigned id,
                                 size_t expected_data)
{
    for (size_t i = 0; i + 6 <= count; ++i) {
        const uint8_t *frame = bytes + i;
        size_t length = frame[3];
        if (frame[0] == 0xff && frame[1] == 0xff && frame[2] == id
            && (length == expected_data + 2 || (length == 2 && frame[4]))
            && i + length + 4 <= count
            && checksum(frame + 2, length + 1) == frame[length + 3]) {
            return frame;
        }
    }
    return NULL;
}

static servo_reply_t exchange(unsigned id, uint8_t instruction, const uint8_t *parameters,
                             size_t parameter_count, size_t expected_data)
{
    uint8_t request[14] = {0xff, 0xff, id, parameter_count + 2, instruction};
    memcpy(request + 5, parameters, parameter_count);
    size_t size = parameter_count + 6;
    request[size - 1] = checksum(request + 2, size - 3);
    servo_reply_t result = {.status = -1, .received = -1};
    uart_flush_input(SERVO_UART);
    if (uart_write_bytes(SERVO_UART, request, size) != (int)size) {
        return result;
    }

    uint8_t bytes[48];
    result.received = uart_read_bytes(SERVO_UART, bytes, sizeof(bytes), pdMS_TO_TICKS(12));
    if (result.received < 0) {
        return result;
    }
    const uint8_t *reply = reply_from(bytes, result.received, id, expected_data);
    if (reply) {
        result.status = reply[4];
        result.has_data = expected_data && reply[3] == expected_data + 2;
        if (result.has_data) {
            memcpy(result.data, reply + 5, expected_data);
        }
    }
    return result;
}

static servo_reply_t read_registers(unsigned id, uint8_t start, uint8_t count, unsigned attempts)
{
    const uint8_t parameters[] = {start, count};
    servo_reply_t reply;
    do {
        reply = exchange(id, 2, parameters, sizeof(parameters), count);
    } while (reply.status < 0 && --attempts);
    return reply;
}

static int word_at(const servo_reply_t *reply, size_t index)
{
    return reply->has_data ? reply->data[index] | (reply->data[index + 1] << 8) : -1;
}

static int byte_at(const servo_reply_t *reply, size_t index)
{
    return reply->has_data ? reply->data[index] : -1;
}

static int move_servo(const char *request, unsigned id, int value, int speed, bool relative,
                      char *response, size_t size)
{
    servo_reply_t mode = read_registers(id, SERVO_MODE, 1, 3);
    if (mode.status != 0 || !mode.has_data || mode.data[0] != 0) {
        return snprintf(response, size, "ERROR %s servo_position_mode\n", request);
    }
    servo_reply_t feedback = read_registers(id, SERVO_POSITION, SERVO_DATA_LEN, 3);
    if (feedback.status != 0 || !feedback.has_data) {
        return snprintf(response, size, "ERROR %s servo_position_unavailable\n", request);
    }
    int position = word_at(&feedback, 0);
    int target = relative ? position + value : value;
    if (position > SERVO_MAX_POSITION || target < 0 || target > SERVO_MAX_POSITION
        || target - position < -SERVO_MAX_MOVE || target - position > SERVO_MAX_MOVE) {
        return snprintf(response, size, "ERROR %s bounds\n", request);
    }
    servo_reply_t phase = read_registers(id, SERVO_PHASE, 1, 3);
    if (phase.status != 0 || !phase.has_data) {
        return snprintf(response, size, "ERROR %s servo_phase_unavailable\n", request);
    }
    bool full_speed = speed == 0;
    // On the alternate servo phase setting, zero stops instead of requesting maximum.
    // Request just above the model's rated no-load speed when zero cannot be used.
    int requested_speed = full_speed && !(phase.data[0] & SERVO_PHASE_ZERO_IS_MAX)
        ? SERVO_FULL_SPEED_FALLBACK : speed;
    int speed_value = phase.data[0] & SERVO_PHASE_FINE_SPEED ? requested_speed : requested_speed / 50;
    int acceleration = full_speed ? 0 : speed <= SERVO_NUDGE_SPEED ? 10 : speed <= 450 ? 25 : 50;
    const uint8_t parameters[] = {
        SERVO_ACCELERATION, acceleration, target & 0xff, target >> 8, 0, 0,
        speed_value & 0xff, speed_value >> 8,
    };
    // Send the goal once. A missing ACK does not tell us whether it took effect.
    servo_reply_t reply = exchange(id, 3, parameters, sizeof(parameters), 0);
    return snprintf(response, size, "%s %s %u %d %d %d %d %d\n",
                    relative ? "SERVO_NUDGE" : "SERVO_MOVE", request, id, position, target, reply.status,
                    speed_value, acceleration);
}

int servo_bus_command(const char *line, char *response, size_t size)
{
    char request[17], extra;
    unsigned id;
    int value, speed = SERVO_NUDGE_SPEED;
    bool nudge = sscanf(line, "SERVO_NUDGE %16[0-9a-f] %3u %3d %c", request, &id, &value, &extra) == 3;
    bool move = !nudge && (sscanf(line, "SERVO_MOVE %16[0-9a-f] %3u %4d %3d %c",
                                 request, &id, &value, &speed, &extra) == 4
                          || sscanf(line, "SERVO_MOVE %16[0-9a-f] %3u %4d %c",
                                    request, &id, &value, &extra) == 3);
    if (!nudge && !move && sscanf(line, "SERVO %16[0-9a-f] %3u %c", request, &id, &extra) != 2) {
        return 0;
    }
    if (id > 253 || (nudge && (!value || value < -SERVO_MAX_NUDGE || value > SERVO_MAX_NUDGE))
        || (move && (value < 0 || value > SERVO_MAX_POSITION
                     || (speed != 0 && (speed < SERVO_NUDGE_SPEED || speed > SERVO_MAX_SPEED || speed % 50))))) {
        return snprintf(response, size, "ERROR %s bounds\n", request);
    }
    if (!initialized) {
        initialized = open_bus() == ESP_OK;
        if (!initialized) {
            return snprintf(response, size, "ERROR %s servo_uart\n", request);
        }
    }
    if (nudge || move) {
        return move_servo(request, id, value, speed, nudge, response, size);
    }
    int idle = gpio_get_level(SERVO_DATA);
    servo_reply_t reply = read_registers(id, SERVO_POSITION, SERVO_DATA_LEN, 1);
    if (reply.received < 0) {
        return snprintf(response, size, "ERROR %s servo_uart\n", request);
    }
    const char *state = reply.status < 0 ? "no_reply" : reply.status ? "servo_error" : "reading";
    int phase = -1;
    if (reply.has_data) {
        servo_reply_t phase_reply = read_registers(id, SERVO_PHASE, 1, 1);
        phase = byte_at(&phase_reply, 0);
    }
    return snprintf(response, size, "SERVO %s %s %u %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                    request, state, id, reply.status, word_at(&reply, 0), byte_at(&reply, 6),
                    byte_at(&reply, 7), reply.received, idle, word_at(&reply, 2),
                    word_at(&reply, 4), byte_at(&reply, 9), byte_at(&reply, 10),
                    word_at(&reply, 11), word_at(&reply, 13), phase);
}
