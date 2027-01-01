#pragma once

#include <stddef.h>

#include "driver/i2c_master.h"

bool ina226_poll(i2c_master_bus_handle_t bus, unsigned sda, unsigned pullup_levels);
void ina226_release(void);
int ina226_command(const char *line, char *response, size_t size);
