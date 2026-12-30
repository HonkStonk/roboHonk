# roboHonk

Place to play with a Pi robot.

## ESP32-S3-Zero coprocessor

Connect one Waveshare ESP32-S3-Zero to a Pi USB-A port with a data-capable USB-C
cable. The Coprocessor panel shows detection, firmware progress, and the current
onboard RGB color. A blank ESP32-S3 or a board running an older RoboHonk build is
updated automatically. The native USB serial ID is shared across Espressif
boards. If the Pi finds unfamiliar firmware or data, use the inline install
button only for the intended ESP32-S3-Zero.

To configure a known board for unattended provisioning, put its USB serial
number on its own line in `~/.config/robohonk/coprocessor-serials` (or under
`$XDG_CONFIG_HOME`). For a configured board that does not answer the RoboHonk
handshake, the Pi verifies the ESP32-S3 chip type and goes directly to upload.
The Coprocessor panel shows USB transfer progress and will retry a failed
connection once while the board stays plugged in.

If the board never shows up over USB, hold BOOT, tap RESET, then release BOOT.
This enters the ROM download mode even when existing firmware has disabled USB.

The firmware uses native USB Serial/JTAG and drives the WS2812 on GPIO21. The
Pi uses newline-delimited requests with matching reply IDs. `HELLO` reports the
firmware build ID and current RGB value. `RGB` sets the three RGB channels and
returns the applied value.

### Drive and ranging

The Pi reads the battery on the ADS1115 and drives camera tilt on PCA9685
channel 4. The ESP32 generates 50 Hz RC pulses on GPIO5 for the left wheel and
GPIO4 for the right wheel. Left encoder A/B uses GPIO7/8 and right encoder A/B
uses GPIO9/10. The VL53L5CX uses GPIO1 for SDA, GPIO2 for SCL, and address
`0x29`. Connect the optional active-low INT output to GPIO3. The ESP32 polls
for data if it misses an interrupt or INT is unwired. The ToF telemetry at
`/coprocessor` reports 16 zones in sensor order, in millimetres, plus the frame
age and number of INT falling edges. Zones without a fresh, valid distance
are null. At startup and while the sensor is missing, the ESP32 probes addresses
`0x08` through `0x77` at 100 kHz. It tries GPIO1/GPIO2 swapped when the
default address does not respond on the documented pins. Ranging starts after the ESP32 reads the expected device ID `0xf0` and revision
`0x02`. The `tof_bus` status lists responding addresses and shows which pins
read high with weak internal pulldowns, before the probes enable internal
pull-ups.

The drive buttons request one relative movement in encoder ticks. The ESP32
returns to neutral on target completion, a stall, reversed encoder feedback,
a timeout, or Stop. It checks final position after the wheels settle. Ground
distance and turn angle depend on the measured wheel circumference, encoder
counts per revolution, and track width.

`GET /coprocessor` reports raw left/right counts, invalid quadrature
transitions, both PWM pulse widths, motion state, and ToF status.
`POST /control_motors` accepts the drive-button actions and a signed wheel
target such as `{"action":"ticks","left":24,"right":-24}`. A 202 response
acknowledges the request. The motion status reports the result.

### Build on another Pi

Install ESP-IDF's Linux prerequisites and pySerial for the Python environment
that runs `roboTrol.py`. The app account needs access to `/dev/ttyACM*` (usually
through the `dialout` group).

```sh
git clone --branch v5.5.2 --depth 1 --recurse-submodules --shallow-submodules \
  https://github.com/espressif/esp-idf.git ~/.local/share/robohonk/esp-idf
~/.local/share/robohonk/esp-idf/install.sh esp32s3
python coprocessor.py --build
```

Set `ROBOHONK_IDF_PATH` if ESP-IDF is installed elsewhere. The Pi keeps the
application, bootloader, and partition-table binaries and their `flash_args`
under `~/.cache/robohonk/firmware/<build-id>/` by default. It reuses a completed
build when flashing the same source version. Reconnect the board after editing
the firmware source to check against the new build.
