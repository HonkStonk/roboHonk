idf_component_register(SRCS "main.c" "motion.c" "tof.c" "ina226.c" "servo_bus.c"
                       REQUIRES esp_driver_rmt esp_driver_usb_serial_jtag esp_driver_gpio esp_driver_ledc esp_driver_i2c esp_driver_uart esp_timer)
if(NOT DEFINED ROBOHONK_VERSION)
    message(FATAL_ERROR "Build with python coprocessor.py --build")
endif()
target_compile_definitions(${COMPONENT_LIB} PRIVATE ROBOHONK_VERSION="${ROBOHONK_VERSION}")
