# roboHonk

RoboHonk is a Raspberry Pi robot with a browser dashboard and an ESP32-S3
coprocessor. Drive it with the arrow keys or touch controls, choose a speed,
and watch the estimated trip distance from the wheel encoders.

<img src="docs/images/robot.jpg" width="720" alt="The RoboHonk robot on the workbench, showing its camera mast, Raspberry Pi, ESP32, and drive wheels">

## Dashboard

![RoboHonk dashboard with the robot camera, drive controls, battery readout, and coprocessor status](docs/images/dashboard.webp)

The Pi camera can show object detections and a 4×4 ToF distance overlay.
Open the battery readout for pack voltage, signed current and power, five-minute
graphs, and logged battery history. The pinout shows where the wheel encoders,
ToF sensor, INA226, and ST3215 servo connect.

| Battery monitoring | Robot pinout |
| --- | --- |
| ![Battery detail panel with pack readings, charge and discharge totals, and graphs](docs/images/battery.webp) | ![Robot pinout with the ESP32-S3, ST3215 pull-up, sensors, wheel wiring, and Raspberry Pi connections](docs/images/pinout.webp) |

Open **Servo** on the dashboard for the ST3215 bench controls and live feedback.

![Servo page with target angle control and live encoder, voltage, and temperature readings](docs/images/servo.webp)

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

The Pi drives camera tilt on PCA9685 channel 4. The ESP32 generates 50 Hz RC pulses on GPIO5 for the left wheel and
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
nudge. Slow, Normal, and Fast target 250, 360, and 450 encoder ticks per
second in straight travel. A new drive command ramps the effort over several
50 Hz frames. If a wheel stops making progress, the controller adds bounded
effort before stopping both wheels. Release, Stop, reversed encoder
feedback, and an expired command still return immediately to neutral.
The maximum drive command is 1500 ± 260 µs. Motor-output duty depends on the
RC driver.

`GET /coprocessor` reports raw left/right counts, invalid quadrature
transitions, both PWM pulse widths, motion state, estimated trip distance,
and ToF status.
`POST /control_motors` still accepts signed wheel targets such as
`{"action":"ticks","left":24,"right":-24}` for short encoder-position tests.
Trip distance accumulates the average signed wheel travel per sample, so
reverse travel adds distance and pivoting in place contributes approximately
zero. The estimate uses 69 mm wheels and 11 × 4 × 21.3 ticks per wheel
revolution. Both values are configurable in `hwDef.py`. The trip starts at
zero when the dashboard service starts.

### Battery monitor

The INA226 shares the ToF sensor's ESP32 I²C bus on GPIO1 (SDA) and GPIO2
(SCL). Connect VCC to ESP32 3V3 and GND to common ground. The firmware looks
for the INA226 at `0x40` at 400 kHz, the same clock speed as the ToF sensor.
Discovery can also scan `0x40` through `0x4f` at 100 kHz and try 25 kHz
register reads at `0x40` and at the most recent address that acknowledged.
The shunt sits in the negative return between battery negative and robot
ground. V+ senses switched pack positive (PACK_TOP), and V− goes to robot
ground.

`GET /coprocessor` shows INA226 detection, sample age, switched bus voltage,
and signed shunt microvolts. The dashboard and `GET /battery` prefer fresh
INA226 readings and report volts, amps, and watts. Positive current and power
mean net charging through the shunt. Negative readings mean discharge.
Current and power use `ina226ShuntOhms` in `hwDef.py`, set to 0.002 Ω for an
R002 shunt.
When the INA226 reading is unavailable, the Pi's ADS1115 supplies voltage
and estimated percentage, with current and power unavailable.

Open the battery readout for five minutes of live charts, session net energy,
and recorded charge and discharge in Ah and Wh. The Pi integrates current and
power and skips gaps in INA226 readings. It records per-minute summaries in
`~/.local/state/robohonk/battery.sqlite3` (or under `$XDG_STATE_HOME`) in
batches about every 15 seconds. The 2S2P pack starts with 7.4 V × 4 Ah, or
29.6 Wh nominal, in `hwDef.py`.

The percentage starts from voltage. After ten minutes of stable voltage with
net pack current at or below 80 mA in magnitude, the estimate can track
measured charge from that voltage anchor. A measurement gap clears the
anchor. Capacity learning uses at least a 20 percentage-point change between
stable low-current readings and a predominantly one-way charge flow. The
dashboard uses the median of recent qualifying windows once two are logged.
These estimates depend on the pack's voltage curve and the measured shunt flow.

### ST3215-7.4V servo bus

The Waveshare ESP32-S3-Zero routes **UART1 TX and RX to GPIO11** for the
ST3215's single-wire half-duplex DATA line. The GPIO is open-drain and
UART1 runs at **1 Mbps, 8N1**. The Pi talks to the ESP32 over its native USB
Serial/JTAG connection.

| Servo connection | ESP32-side wiring |
| --- | --- |
| DATA | GPIO11 through a 330 Ω series resistor. Use a half-duplex buffer for DATA levels beyond the ESP32-S3 GPIO input range. |
| DATA pull-up | 2.2 kΩ from ESP32 3V3 to DATA, on the servo side of the series resistor. |
| GND | Common ground between ESP32 GND and the servo supply. |
| Power | Separate 4–7.4 V servo supply. ESP32 3V3 supplies the pull-up. |

`GET /servo-bus?id=1` reads encoder position, shaft speed, motor drive duty,
motor phase current, supply voltage, temperature, the moving flag, and status
if the servo replies. The firmware checks the reply checksum and ignores
the echo of its own request.

`POST /servo-bus/nudge` accepts a servo ID and signed offset of up to
24 ticks. It checks position mode and reads the current position before
sending one slow relative move. Read feedback afterward to confirm travel
even if the write acknowledgement was lost.

The **Servo** page at `/servo` takes the opening position as 0° and offers
up to ±90° for ID 1, within the encoder's single-turn range. Slow, Normal,
and Fast target about 9, 40, and 79°/s. **Max** requests full speed and
maximum acceleration. The page sends an absolute target through
`POST /servo-bus/move` when you select **Move to target** or **Return to 0°**
and uses encoder feedback to confirm the move.

### Camera detection models

The camera card can switch among installed IMX500 object-detection models.
The first startup uses MobileNet SSD v2. After a successful switch, RoboHonk
saves the choice in `~/.config/robohonk/camera-model` (or under
`$XDG_CONFIG_HOME`) and loads it after reboot. NanoDet Plus comes from the
Raspberry Pi model package. YOLO11n is offered when the official
`imx500_network_yolo11n_pp.rpk` is present in `/usr/share/imx500-models/` or
`~/.local/share/robohonk/models/`. Video pauses while the sensor powers down,
loads the network, and starts streaming again. The picker shows camera-reported
upload progress when available. If a model fails to load, RoboHonk tries to
restore the prior model and can fall back to video without detections.

The app reads model-specific label and box metadata, then passes normalized
corner coordinates to Picamera2 for projection into the camera image. Its
confidence threshold is 0.5. The dashboard draws optional box and range
overlays over either stream size without encoding separate video feeds.

Use **Boxes** for class labels and **ToF** for the projected 4×4 range grid.
The dashboard saves both selections on the Pi and restores them on reboot.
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

**Pi health** also has **Reboot Pi** and **Shut down Pi** controls. Each asks
for confirmation. The dashboard service account needs passwordless sudo
permission for `/usr/bin/systemctl --no-block reboot` and
`/usr/bin/systemctl --no-block poweroff`.

The Pi's IMX500 driver can leave processes stuck in the kernel after a crash.
On the robot's Raspberry Pi, the systemd drop-ins in `tools/` give normal
reboots 150 seconds before falling back to forced reboot and enable the
hardware watchdog to recover if systemd itself stalls. Install them on a
dedicated Raspberry Pi with `/dev/watchdog0` from the repository root.

```sh
sudo install -D -m 0644 tools/robohonk-reboot-timeout.conf /etc/systemd/system/reboot.target.d/robohonk-reboot-timeout.conf
sudo install -D -m 0644 tools/robohonk-watchdog.conf /etc/systemd/system.conf.d/robohonk-watchdog.conf
sudo systemctl daemon-reexec
```

### SD card backup and restore

Open **Pi health** and select **Back up now**. The Pi builds a flashable
`.img` on `//192.168.1.196/HonkServer/Backup/robopi`, checks its filesystems,
and shows copy progress and the last successful backup. Each image has the logical size of the
original card, about 32 GB on this Pi. The job copies live files into fresh
filesystems and makes a second pass for changes. Avoid upgrades or writing
important application data while the copy runs.
New image filenames show the backup start time in the Pi's local timezone
with its UTC offset. The dashboard's last backup time shows when it finished.

On Windows, open **Restore from image** for the selected image's path under
`Y:\Backup\robopi`. You can also browse that folder directly if the Pi is
offline. In Raspberry Pi Imager, choose **Use custom** and write the image to
a spare SD card with at least the original card's capacity in bytes.

Install the root-owned backup helper and service from the repository root.
The Pi needs `cifs-utils`, `rsync`, `dosfstools`, and `e2fsprogs`. The app
account needs passwordless sudo for
`/usr/bin/systemctl --no-block start robohonk-backup.service`.

```sh
sudo install -D -m 0644 tools/backup_sd.py /usr/local/lib/robohonk/backup_sd.py
sudo install -D -m 0644 tools/robohonk-backup.service /etc/systemd/system/robohonk-backup.service
sudo systemctl daemon-reload
sudo install -d -m 0755 /etc/robohonk
sudo touch /etc/robohonk/backup-smb.credentials
sudo chown root:root /etc/robohonk/backup-smb.credentials
sudo chmod 600 /etc/robohonk/backup-smb.credentials
sudoedit /etc/robohonk/backup-smb.credentials
```

In the credentials file, put `username=...` and `password=...` on separate
lines. Add `domain=...` only if the NAS requires it. Give the backup account
access to the NAS backup folder. The credentials file is excluded from new
images. Re-enter it on a restored card to enable future backups.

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
