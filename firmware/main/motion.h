#pragma once

#include <stddef.h>

void motion_init(void);
int motion_command(const char *line, char *response, size_t size);
