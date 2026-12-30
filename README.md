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
are null. At startup and while the sensor is missing, the ESP32 checks the bus
and sends up to nine recovery clocks if SDA is held low while SCL is high.
It probes addresses `0x08` through `0x77` at 100 kHz and tries GPIO1/GPIO2
swapped if the documented bus is idle and the default address does not
respond. Register transfers use 400 kHz. Ranging begins at 20 frames per second
in 4×4 mode after the ESP32 reads device ID `0xf0` and revision `0x02`. The Pi
reads the latest frame about five times per second, and the dashboard polls
about four times per second. If ranging stalls, the ESP32 retries initialization.
The `tof_bus`
status lists responding addresses and shows which pins read high with weak
internal pulldowns, before the probes enable internal pull-ups.

The drive buttons and arrow keys drive while held. A quick tap gives a short
nudge. The Pi refreshes the command while the control is held. The ESP32
returns to neutral on release, Stop, a stall, reversed encoder feedback, or
if the command expires. It adjusts PWM for each wheel using encoder speed and
the measured forward and reverse effort settings.

`GET /coprocessor` reports raw left/right counts, invalid quadrature
transitions, both PWM pulse widths, motion state, and ToF status.
`POST /control_motors` still accepts signed wheel targets such as
`{"action":"ticks","left":24,"right":-24}` for short encoder-position tests.
Ground distance and turn angle depend on the measured wheel circumference,
encoder counts per revolution, and track width.

### Camera detection models

The camera card can switch among installed IMX500 object-detection models.
MobileNet SSD v2 starts by default. NanoDet Plus comes from the Raspberry Pi
model package. YOLO11n is offered when the official
\`imx500_network_yolo11n_pp.rpk\` is present in \`/usr/share/imx500-models/\` or
\`~/.local/share/robohonk/models/\`. The model stays on the AI Camera. The
first upload of a new network can take tens of seconds. The picker shows
camera-reported upload progress when available, followed by camera startup.

The app reads model-specific label and box metadata, then passes normalized
corner coordinates to Picamera2 for projection into the camera image. Its
confidence threshold is 0.5. The dashboard draws optional box and range
overlays over either stream size without encoding separate video feeds.

Use **Boxes** for class labels and **ToF** for the projected 4×4 range grid.
With both enabled, a box receives an approximate distance when recent
overlapping zones provide a consistent result. The grid uses nominal lens
angles and the camera crop, assuming parallel optical axes. It has not been
calibrated for the physical offset between the two sensors.

### Pi health

The dashboard shows CPU temperature and the Pi's sampled 5 V input. The Pi
health button opens a summary with power and thermal flags, Wi-Fi, load, memory,
storage, and uptime. The `tools/robohonk-health.service` user service samples
power and Wi-Fi about every 20 seconds and writes a rotating log at
`~/.local/state/robohonk/health.jsonl` with resource counters and local HTTP timing.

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
