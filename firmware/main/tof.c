#include "tof.h"
#include "ina226.h"

#include <inttypes.h>
#include <stdio.h>

#include "esp_err.h"
#include "esp_rom_sys.h"

#include "esp_timer.h"
#include "vl53l5cx_api.h"

#define ZONE_COUNT 16
#define TOF_BUS_HZ 400000
#define TOF_FRAME_HZ 20
#define TOF_ADDRESS 0x29
#define TOF_INT GPIO_NUM_3
#define I2C_TIMEOUT_MS 100

typedef struct {
    int device_id;
    int revision_id;
    esp_err_t io_error;
    uint8_t init_status;
    const char *io_step;
} sensor_diagnostics_t;

static VL53L5CX_Configuration sensor;
static VL53L5CX_ResultsData results;
static portMUX_TYPE frame_lock = portMUX_INITIALIZER_UNLOCKED;
static const char *state = "starting";
static int16_t distances[ZONE_COUNT];
static int64_t frame_time;
static uint32_t frames;
static uint32_t interrupt_edges;
static bool interrupt_enabled;
static sensor_diagnostics_t diagnostics = {.device_id = -1, .revision_id = -1};

static void tof_interrupt(void *task)
{
    BaseType_t wake = pdFALSE;
    portENTER_CRITICAL_ISR(&frame_lock);
    ++interrupt_edges;
    portEXIT_CRITICAL_ISR(&frame_lock);
    vTaskNotifyGiveFromISR((TaskHandle_t)task, &wake);
    if (wake) {
        portYIELD_FROM_ISR();
    }
}

static void setup_interrupt(void)
{
    const gpio_config_t input = {
        .pin_bit_mask = 1ULL << TOF_INT,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .intr_type = GPIO_INTR_NEGEDGE,
    };
    bool enabled = gpio_config(&input) == ESP_OK
        && gpio_isr_handler_add(TOF_INT, tof_interrupt, xTaskGetCurrentTaskHandle()) == ESP_OK;
    portENTER_CRITICAL(&frame_lock);
    interrupt_enabled = enabled;
    portEXIT_CRITICAL(&frame_lock);
}

static void set_state(const char *next)
{
    portENTER_CRITICAL(&frame_lock);
    state = next;
    frame_time = 0;
    portEXIT_CRITICAL(&frame_lock);
}

typedef struct {
    uint8_t acknowledged[16];
    unsigned attempted;
    unsigned errors;
    unsigned unstable;
    unsigned idle;
} bus_scan_t;

static bus_scan_t last_scan[2];
static unsigned scan_count;
static unsigned external_high;
static unsigned selected_address;
static unsigned selected_sda;

static i2c_master_bus_handle_t open_bus(bool reversed)
{
    const i2c_master_bus_config_t config = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = reversed ? GPIO_NUM_2 : GPIO_NUM_1,
        .scl_io_num = reversed ? GPIO_NUM_1 : GPIO_NUM_2,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    i2c_master_bus_handle_t bus = NULL;
    i2c_new_master_bus(&config, &bus);
    return bus;
}

static unsigned line_levels(void)
{
    return gpio_get_level(GPIO_NUM_1) | (gpio_get_level(GPIO_NUM_2) << 1);
}

static unsigned sample_with_weak_pulldowns(void)
{
    const gpio_config_t input = {
        .pin_bit_mask = (1ULL << GPIO_NUM_1) | (1ULL << GPIO_NUM_2),
        .mode = GPIO_MODE_INPUT,
        .pull_down_en = GPIO_PULLDOWN_ENABLE,
    };
    gpio_config(&input);
    vTaskDelay(pdMS_TO_TICKS(2));
    unsigned levels = line_levels();
    gpio_set_pull_mode(GPIO_NUM_1, GPIO_FLOATING);
    gpio_set_pull_mode(GPIO_NUM_2, GPIO_FLOATING);
    return levels;
}

static void clear_stalled_bus(void)
{
    const gpio_config_t input = {
        .pin_bit_mask = (1ULL << GPIO_NUM_1) | (1ULL << GPIO_NUM_2),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
    };
    gpio_config(&input);
    esp_rom_delay_us(20);
    if (line_levels() != 2) {
        return;
    }

    // Release both lines before enabling their open-drain outputs.
    gpio_set_level(GPIO_NUM_1, 1);
    gpio_set_level(GPIO_NUM_2, 1);
    gpio_set_direction(GPIO_NUM_1, GPIO_MODE_INPUT_OUTPUT_OD);
    gpio_set_direction(GPIO_NUM_2, GPIO_MODE_INPUT_OUTPUT_OD);

    for (unsigned pulse = 0; pulse < 9 && line_levels() == 2; ++pulse) {
        gpio_set_level(GPIO_NUM_2, 0);
        esp_rom_delay_us(10);
        gpio_set_level(GPIO_NUM_2, 1);
        esp_rom_delay_us(10);
    }

    // End the interrupted transfer with a STOP if SCL can rise.
    gpio_set_level(GPIO_NUM_2, 0);
    gpio_set_level(GPIO_NUM_1, 0);
    esp_rom_delay_us(10);
    gpio_set_level(GPIO_NUM_2, 1);
    esp_rom_delay_us(10);
    gpio_set_level(GPIO_NUM_1, 1);
    esp_rom_delay_us(10);
    gpio_config(&input);
}

static void scan_bus(i2c_master_bus_handle_t bus, bus_scan_t *result)
{
    if (!bus) {
        result->errors = 1;
        return;
    }
    vTaskDelay(pdMS_TO_TICKS(2));
    result->idle = line_levels();
    if (result->idle != 3) {
        result->errors = 1;
        return;
    }
    // Address-only probes at 100 kHz. Skip the reserved 7-bit addresses.
    for (unsigned address = 0x08; address <= 0x77; ++address) {
        ++result->attempted;
        esp_err_t probe = i2c_master_probe(bus, address, 25);
        if (probe == ESP_OK) {
            // Reject one-off ACKs on a bus whose lines may be floating.
            if (i2c_master_probe(bus, address, 25) == ESP_OK
                && i2c_master_probe(bus, address, 25) == ESP_OK) {
                result->acknowledged[address / 8] |= 1U << (address % 8);
            } else {
                ++result->unstable;
            }
        } else if (probe != ESP_ERR_NOT_FOUND) {
            ++result->errors;
        }
    }
}

static bool saw_address(const bus_scan_t *scan, unsigned address)
{
    return scan->acknowledged[address / 8] & (1U << (address % 8));
}

static esp_err_t read_id_register(i2c_master_dev_handle_t device, uint8_t reg, int *value)
{
    const uint8_t index[] = {0, reg};
    uint8_t data;
    esp_err_t error = i2c_master_transmit_receive(device, index, sizeof(index), &data, 1, I2C_TIMEOUT_MS);
    if (error == ESP_OK) {
        *value = data;
    }
    return error;
}

static bool identify_sensor(i2c_master_bus_handle_t bus, unsigned address, sensor_diagnostics_t *probe)
{
    const i2c_device_config_t config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = address,
        .scl_speed_hz = TOF_BUS_HZ,
        .scl_wait_us = 20000,
    };
    probe->io_step = "open";
    probe->io_error = i2c_master_bus_add_device(bus, &config, &sensor.platform.handle);
    if (probe->io_error != ESP_OK) {
        return false;
    }
    sensor.platform.address = address << 1;

    // ST's ID sequence selects page 0, reads the device and revision, then restores page 2.
    const uint8_t select_page[] = {0x7f, 0xff, 0};
    const uint8_t restore_page[] = {0x7f, 0xff, 2};
    i2c_master_dev_handle_t device = sensor.platform.handle;
    probe->io_step = "select_page";
    probe->io_error = i2c_master_transmit(device, select_page, sizeof(select_page), I2C_TIMEOUT_MS);
    if (probe->io_error == ESP_OK) {
        probe->io_step = "device_id";
        probe->io_error = read_id_register(device, 0, &probe->device_id);
        if (probe->io_error == ESP_OK) {
            probe->io_step = "revision_id";
            probe->io_error = read_id_register(device, 1, &probe->revision_id);
        }
        esp_err_t restore = i2c_master_transmit(device, restore_page, sizeof(restore_page), I2C_TIMEOUT_MS);
        if (probe->io_error == ESP_OK) {
            probe->io_step = "restore_page";
            probe->io_error = restore;
        }
    }
    if (probe->io_error == ESP_OK && probe->device_id == 0xf0 && probe->revision_id == 0x02) {
        return true;
    }
    i2c_master_bus_rm_device(device);
    return false;
}

static void read_frames(i2c_master_bus_handle_t bus, unsigned sda, unsigned powered_lines)
{
    set_state("waiting");
    int64_t last_frame = esp_timer_get_time();
    while (esp_timer_get_time() - last_frame < 2000000) {
        // Fall back to the data-ready register if INT is unwired or a pulse was missed.
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1000 / TOF_FRAME_HZ));
        ina226_poll(bus, sda, powered_lines);
        uint8_t ready = 0;
        if (vl53l5cx_check_data_ready(&sensor, &ready)
            || (ready && vl53l5cx_get_ranging_data(&sensor, &results))) {
            set_state("read_error");
        } else if (ready) {
            last_frame = esp_timer_get_time();
            portENTER_CRITICAL(&frame_lock);
            for (int i = 0; i < ZONE_COUNT; ++i) {
                bool valid = results.nb_target_detected[i] > 0
                             && results.target_status[i] == 5 && results.distance_mm[i] > 0;
                distances[i] = valid ? results.distance_mm[i] : -1;
            }
            ++frames;
            frame_time = last_frame;
            state = "ranging";
            portEXIT_CRITICAL(&frame_lock);
        }
    }
    set_state("read_error");
}

static void range_task(void *arg)
{
    setup_interrupt();
    while (true) {
        bus_scan_t scans[2] = {0};
        unsigned powered_lines = sample_with_weak_pulldowns();
        clear_stalled_bus();
        portENTER_CRITICAL(&frame_lock);
        external_high = powered_lines;
        ++scan_count;
        memset(last_scan, 0, sizeof(last_scan));
        portEXIT_CRITICAL(&frame_lock);

        const char *failure = "no_ack";
        bool have_probe = false;
        bool waited_on_bus = false;
        for (int reversed = 0; reversed < 2; ++reversed) {
            // Only try swapped pins when the documented bus was idle and
            // the default target did not answer.
            if (reversed && (scans[0].idle != 3 || saw_address(&scans[0], TOF_ADDRESS))) {
                break;
            }
            i2c_master_bus_handle_t bus = open_bus(reversed);
            bus_scan_t *scan = &scans[reversed];
            scan_bus(bus, scan);
            portENTER_CRITICAL(&frame_lock);
            last_scan[reversed] = *scan;
            portEXIT_CRITICAL(&frame_lock);
            if (scan->errors && !have_probe) {
                failure = "bus_error";
            }
            if (!bus) {
                continue;
            }

            unsigned sda = reversed ? 2 : 1;
            bool ina_present = ina226_poll(bus, sda, powered_lines);
            // The INA226 address range is reserved on this shared bus. The
            // VL53L5CX ID sequence writes to the device before reading its ID.
            for (unsigned address = 0x08; address <= 0x77; ++address) {
                if ((address >= 0x40 && address <= 0x4f) || !saw_address(scan, address)) {
                    continue;
                }
                sensor_diagnostics_t probe = {.device_id = -1, .revision_id = -1};
                bool identified = identify_sensor(bus, address, &probe);
                bool report = identified || !have_probe || (address == TOF_ADDRESS && !reversed);
                if (report) {
                    portENTER_CRITICAL(&frame_lock);
                    diagnostics = probe;
                    portEXIT_CRITICAL(&frame_lock);
                    have_probe = true;
                    failure = probe.io_error == ESP_OK ? "bad_id" : "id_read_error";
                }
                if (!identified) {
                    continue;
                }
                portENTER_CRITICAL(&frame_lock);
                selected_address = address;
                selected_sda = sda;
                portEXIT_CRITICAL(&frame_lock);
                set_state("initializing");
                uint8_t status = vl53l5cx_init(&sensor);
                if (!status) status = vl53l5cx_set_resolution(&sensor, VL53L5CX_RESOLUTION_4X4);
                if (!status) status = vl53l5cx_set_ranging_frequency_hz(&sensor, TOF_FRAME_HZ);
                if (!status) status = vl53l5cx_start_ranging(&sensor);
                if (!status) {
                    read_frames(bus, sda, powered_lines);
                    ina226_release();
                    i2c_master_bus_rm_device(sensor.platform.handle);
                    i2c_del_master_bus(bus);
                    failure = "read_error";
                    goto retry;
                }
                portENTER_CRITICAL(&frame_lock);
                diagnostics.init_status = status;
                selected_address = selected_sda = 0;
                portEXIT_CRITICAL(&frame_lock);
                failure = "init_error";
                i2c_master_bus_rm_device(sensor.platform.handle);
            }
            bool try_reversed = !reversed && !ina_present && scan->idle == 3
                                && !saw_address(scan, TOF_ADDRESS);
            if (!try_reversed) {
                set_state(failure);
                // Keep battery telemetry live while the ToF is missing or retrying.
                int64_t retry_at = esp_timer_get_time() + 2500000;
                while (esp_timer_get_time() < retry_at) {
                    ina226_poll(bus, sda, powered_lines);
                    vTaskDelay(pdMS_TO_TICKS(40));
                }
                waited_on_bus = true;
            }
            ina226_release();
            i2c_del_master_bus(bus);
            if (!try_reversed) {
                break;
            }
        }
retry:
        portENTER_CRITICAL(&frame_lock);
        selected_address = selected_sda = 0;
        if (!have_probe) {
            diagnostics = (sensor_diagnostics_t){.device_id = -1, .revision_id = -1};
        }
        portEXIT_CRITICAL(&frame_lock);
        set_state(failure);
        if (!waited_on_bus) {
            vTaskDelay(pdMS_TO_TICKS(2500));
        }
    }
}

void tof_init(void)
{
    if (xTaskCreate(range_task, "tof", 6144, NULL, 3, NULL) != pdPASS) {
        set_state("task_error");
    }
}

static int scan_response(const char *id, char *response, size_t size)
{
    bus_scan_t scans[2];
    portENTER_CRITICAL(&frame_lock);
    memcpy(scans, last_scan, sizeof(scans));
    unsigned count = scan_count;
    unsigned high = external_high;
    unsigned address = selected_address;
    unsigned sda = selected_sda;
    portEXIT_CRITICAL(&frame_lock);
    int length = snprintf(response, size, "I2C %s %u %u %u %u", id, count, high, address, sda);
    for (int i = 0; i < 2; ++i) {
        length += snprintf(response + length, size - length, " %u %u %u %u ",
                           scans[i].attempted, scans[i].errors, scans[i].unstable, scans[i].idle);
        for (size_t j = 0; j < sizeof(scans[i].acknowledged); ++j) {
            length += snprintf(response + length, size - length, "%02x", scans[i].acknowledged[j]);
        }
    }
    length += snprintf(response + length, size - length, "\n");
    return length;
}

int tof_command(const char *line, char *response, size_t size)
{
    char id[17], extra;
    if (sscanf(line, "I2C %16[0-9a-f] %c", id, &extra) == 1) {
        return scan_response(id, response, size);
    }
    if (sscanf(line, "TOF %16[0-9a-f] %c", id, &extra) != 1) {
        return 0;
    }
    int16_t zones[ZONE_COUNT];
    portENTER_CRITICAL(&frame_lock);
    const char *current = state;
    int64_t sampled_at = frame_time;
    uint32_t sequence = frames;
    uint32_t edges = interrupt_edges;
    bool irq_enabled = interrupt_enabled;
    sensor_diagnostics_t probe = diagnostics;
    memcpy(zones, distances, sizeof(zones));
    portEXIT_CRITICAL(&frame_lock);
    int64_t age = sampled_at ? (esp_timer_get_time() - sampled_at) / 1000 : -1;
    int length = snprintf(response, size, "TOF %s %s %" PRIu32 " %" PRId64,
                          id, current, sequence, age);
    for (int i = 0; i < ZONE_COUNT; ++i) {
        length += snprintf(response + length, size - length, " %d",
                           age >= 0 && age <= 300 ? zones[i] : -1);
    }
    length += snprintf(response + length, size - length,
                       " %d %d %d %u %d %" PRIu32 " %s %u %u\n",
                       probe.device_id, probe.revision_id, (int)probe.io_error, probe.init_status,
                       irq_enabled ? gpio_get_level(TOF_INT) : -1, edges,
                       probe.io_error ? probe.io_step : "-", TOF_BUS_HZ / 1000U, TOF_FRAME_HZ);
    return length;
}
