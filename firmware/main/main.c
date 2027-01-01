#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "driver/rmt_tx.h"
#include "driver/usb_serial_jtag.h"
#include "esp_check.h"
#include "esp_rom_sys.h"
#include "freertos/FreeRTOS.h"
#include "ina226.h"
#include "motion.h"
#include "servo_bus.h"
#include "tof.h"

#define LED_GPIO 21
#define RMT_HZ 10000000

static rmt_channel_handle_t led_channel;
static rmt_encoder_handle_t led_encoder;
static unsigned red, green, blue;

static esp_err_t set_led(unsigned r, unsigned g, unsigned b)
{
    const uint8_t grb[] = {g, r, b};
    const rmt_transmit_config_t tx = {0};
    esp_err_t result = rmt_transmit(led_channel, led_encoder, grb, sizeof(grb), &tx);
    if (result != ESP_OK) {
        return result;
    }
    result = rmt_tx_wait_all_done(led_channel, 100);
    esp_rom_delay_us(80);
    if (result == ESP_OK) {
        red = r;
        green = g;
        blue = b;
    }
    return result;
}

static void handle_command(const char *line)
{
    char id[17], extra;
    char response[256];
    unsigned r, g, b;
    int length;

    if (sscanf(line, "HELLO %16[0-9a-f] %c", id, &extra) == 1) {
        length = snprintf(response, sizeof(response), "ROBOHONK %s %s %u %u %u\n",
                          ROBOHONK_VERSION, id, red, green, blue);
    } else if (sscanf(line, "RGB %16[0-9a-f] %3u %3u %3u %c", id, &r, &g, &b, &extra) == 4
               && r <= 255 && g <= 255 && b <= 255) {
        if (set_led(r, g, b) == ESP_OK) {
            length = snprintf(response, sizeof(response), "OK %s %u %u %u\n", id, red, green, blue);
        } else {
            length = snprintf(response, sizeof(response), "ERROR %s led\n", id);
        }
    } else {
        length = motion_command(line, response, sizeof(response));
        if (!length) {
            length = tof_command(line, response, sizeof(response));
        }
        if (!length) {
            length = ina226_command(line, response, sizeof(response));
        }
        if (!length) {
            length = servo_bus_command(line, response, sizeof(response));
        }
        if (!length) {
            return;
        }
    }
    usb_serial_jtag_write_bytes(response, length, pdMS_TO_TICKS(100));
}

void app_main(void)
{
    motion_init();
    const rmt_tx_channel_config_t channel = {
        .gpio_num = LED_GPIO,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = RMT_HZ,
        .mem_block_symbols = 48,
        .trans_queue_depth = 1,
    };
    const rmt_bytes_encoder_config_t encoder = {
        .bit0 = { .level0 = 1, .duration0 = 4, .level1 = 0, .duration1 = 9 },
        .bit1 = { .level0 = 1, .duration0 = 8, .level1 = 0, .duration1 = 5 },
        .flags.msb_first = 1,
    };
    ESP_ERROR_CHECK(rmt_new_tx_channel(&channel, &led_channel));
    ESP_ERROR_CHECK(rmt_new_bytes_encoder(&encoder, &led_encoder));
    ESP_ERROR_CHECK(rmt_enable(led_channel));
    ESP_ERROR_CHECK(set_led(0, 0, 0));

    usb_serial_jtag_driver_config_t usb = {
        .tx_buffer_size = 512,
        .rx_buffer_size = 512,
    };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb));
    tof_init();

    uint8_t incoming[64];
    char line[64];
    size_t used = 0;
    bool overflow = false;
    while (true) {
        int count = usb_serial_jtag_read_bytes(incoming, sizeof(incoming), portMAX_DELAY);
        for (int i = 0; i < count; ++i) {
            if (incoming[i] == '\n') {
                if (!overflow) {
                    line[used] = '\0';
                    handle_command(line);
                }
                used = 0;
                overflow = false;
            } else if (incoming[i] != '\r') {
                if (used < sizeof(line) - 1) {
                    line[used++] = incoming[i];
                } else {
                    overflow = true;
                }
            }
        }
    }
}
