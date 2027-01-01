#include "ina226.h"

#include <inttypes.h>
#include <stdio.h>

#include "driver/i2c_master.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"

#define INA226_TIMEOUT_MS 25
#define INA226_REG_CONFIG 0x00
#define INA226_REG_SHUNT 0x01
#define INA226_REG_BUS 0x02
#define INA226_REG_MANUFACTURER 0xfe
#define INA226_REG_DIE_ID 0xff

typedef struct {
    const char *state;
    unsigned address;
    unsigned sda;
    unsigned pullup_levels;
    unsigned bus_khz;
    unsigned probed_address;
    int manufacturer_id;
    int die_id;
    int64_t sampled_at;
    int16_t shunt_raw;
    uint16_t bus_raw;
} battery_sample_t;

static portMUX_TYPE sample_lock = portMUX_INITIALIZER_UNLOCKED;
static battery_sample_t sample = {.state = "starting", .manufacturer_id = -1, .die_id = -1};
static i2c_master_dev_handle_t device;
static battery_sample_t identity;
static unsigned search_attempt;
static unsigned last_acknowledged_address;
static int64_t next_sample_at;

static void publish(battery_sample_t next)
{
    portENTER_CRITICAL(&sample_lock);
    sample = next;
    portEXIT_CRITICAL(&sample_lock);
}

static esp_err_t read_register(i2c_master_dev_handle_t device, uint8_t reg, uint16_t *value)
{
    uint8_t data[2];
    esp_err_t error = i2c_master_transmit_receive(device, &reg, 1, data, sizeof(data), INA226_TIMEOUT_MS);
    if (error == ESP_OK) {
        *value = ((uint16_t)data[0] << 8) | data[1];
    }
    return error;
}

static i2c_master_dev_handle_t identify(i2c_master_bus_handle_t bus, unsigned address,
                                        unsigned bus_khz, battery_sample_t *result)
{
    const i2c_device_config_t config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = address,
        .scl_speed_hz = bus_khz * 1000,
    };
    i2c_master_dev_handle_t target;
    if (i2c_master_bus_add_device(bus, &config, &target) != ESP_OK) {
        result->state = "bus_error";
        return NULL;
    }
    uint16_t manufacturer, die;
    if (read_register(target, INA226_REG_MANUFACTURER, &manufacturer) == ESP_OK) {
        result->state = "read_error";
        result->manufacturer_id = manufacturer;
        if (read_register(target, INA226_REG_DIE_ID, &die) == ESP_OK) {
            result->die_id = die;
            if (manufacturer == 0x5449 && (die >> 4) == 0x226) {
                result->address = address;
                return target;
            }
            result->state = "bad_id";
        }
    }
    i2c_master_bus_rm_device(target);
    return NULL;
}

static i2c_master_dev_handle_t find_device(i2c_master_bus_handle_t bus, battery_sample_t *result)
{
    static const unsigned speeds_khz[] = {400, 100, 25};
    unsigned bus_khz = speeds_khz[search_attempt++ % 3];
    result->bus_khz = bus_khz;
    result->state = "no_ack";
    result->manufacturer_id = -1;
    result->die_id = -1;

    if (bus_khz != 100) {
        // The factory straps select 0x40. Try an actual register transfer at
        // alternate speeds because ESP-IDF's address-only probe always uses 100 kHz.
        i2c_master_dev_handle_t target = identify(bus, 0x40, bus_khz, result);
        if (!target && last_acknowledged_address && last_acknowledged_address != 0x40) {
            result->state = "no_ack";
            result->manufacturer_id = -1;
            result->die_id = -1;
            return identify(bus, last_acknowledged_address, bus_khz, result);
        }
        return target;
    }

    for (unsigned address = 0x40; address <= 0x4f; ++address) {
        esp_err_t probe = i2c_master_probe(bus, address, INA226_TIMEOUT_MS);
        if (probe == ESP_ERR_NOT_FOUND) {
            continue;
        }
        if (probe != ESP_OK) {
            result->state = "bus_error";
            break;
        }
        last_acknowledged_address = address;
        result->probed_address = address;
        result->state = "read_error";
        result->manufacturer_id = -1;
        result->die_id = -1;
        i2c_master_dev_handle_t target = identify(bus, address, bus_khz, result);
        if (target) {
            return target;
        }
    }
    return NULL;
}

static void close_device(void)
{
    if (device) {
        i2c_master_bus_rm_device(device);
        device = NULL;
    }
}

void ina226_release(void)
{
    close_device();
    search_attempt = 0;
    next_sample_at = 0;
}

bool ina226_poll(i2c_master_bus_handle_t bus, unsigned sda, unsigned pullup_levels)
{
    int64_t now = esp_timer_get_time();
    if (now < next_sample_at) {
        return device != NULL;
    }

    battery_sample_t next = {.sda = sda, .pullup_levels = pullup_levels};
    if (!device) {
        device = find_device(bus, &next);
        if (device) {
            // 16 averages, 1.1 ms per conversion, continuous shunt and bus.
            const uint8_t setup[] = {INA226_REG_CONFIG, 0x45, 0x27};
            if (i2c_master_transmit(device, setup, sizeof(setup), INA226_TIMEOUT_MS) == ESP_OK) {
                next.state = "starting";
                identity = next;
                next_sample_at = esp_timer_get_time() + 40000;
                publish(next);
                return true;
            }
            next.state = "config_error";
            close_device();
        }
    } else {
        uint16_t shunt, voltage;
        next = identity;
        if (read_register(device, INA226_REG_SHUNT, &shunt) == ESP_OK
            && read_register(device, INA226_REG_BUS, &voltage) == ESP_OK) {
            next.state = "reading";
            next.sampled_at = esp_timer_get_time();
            next.shunt_raw = (int16_t)shunt;
            next.bus_raw = voltage;
            next_sample_at = next.sampled_at + 200000;
            publish(next);
            return true;
        }
        next.state = "read_error";
        close_device();
    }
    next_sample_at = esp_timer_get_time() + 1000000;
    publish(next);
    return false;
}

int ina226_command(const char *line, char *response, size_t size)
{
    char id[17], extra;
    if (sscanf(line, "INA226 %16[0-9a-f] %c", id, &extra) != 1) {
        return 0;
    }
    portENTER_CRITICAL(&sample_lock);
    battery_sample_t current = sample;
    portEXIT_CRITICAL(&sample_lock);
    int64_t age_ms = current.sampled_at ? (esp_timer_get_time() - current.sampled_at) / 1000 : -1;
    return snprintf(response, size, "INA226 %s %s %u %" PRId64 " %u %d %u %u %u %u %d %d\n",
                    id, current.state, current.address, age_ms, current.bus_raw, current.shunt_raw,
                    current.sda, current.pullup_levels, current.bus_khz, current.probed_address,
                    current.manufacturer_id, current.die_id);
}
