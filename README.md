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

Set `ROBOHONK_IDF_PATH` if ESP-IDF is installed elsewhere. Builds are cached by
source version under `~/.cache/robohonk/firmware`. Reconnect the board after
editing the firmware source to check against the new build.
