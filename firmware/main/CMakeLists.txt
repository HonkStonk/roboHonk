idf_component_register(SRCS "main.c"
                       REQUIRES esp_driver_rmt esp_driver_usb_serial_jtag)
if(NOT DEFINED ROBOHONK_VERSION)
    message(FATAL_ERROR "Build with python coprocessor.py --build")
endif()
target_compile_definitions(${COMPONENT_LIB} PRIVATE ROBOHONK_VERSION="${ROBOHONK_VERSION}")
