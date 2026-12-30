#pragma once

#include <stddef.h>

void tof_init(void);
int tof_command(const char *line, char *response, size_t size);
