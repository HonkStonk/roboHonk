"""Discover and provision one USB-attached RoboHonk coprocessor."""
import argparse
from collections import deque
from concurrent.futures import Future
import fcntl
import hashlib
import logging
import math
import os
from pathlib import Path
import re
import secrets
from selectors import DefaultSelector, EVENT_READ
import subprocess
import tempfile
from threading import Event, Lock, Thread
import time

import serial
from serial.tools import list_ports
import hwDef


FIRMWARE = Path(__file__).resolve().with_name("firmware")
IDF_PATH = Path(os.environ.get(
    "ROBOHONK_IDF_PATH", Path.home() / ".local/share/robohonk/esp-idf"
)).expanduser().resolve()
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "robohonk"
USB_SERIAL_JTAG = (0x303A, 0x1001)
FLASH_SIZE = 4 * 1024 * 1024
FLASH_BAUD = 921600
TRUSTED_SERIALS = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "robohonk" / "coprocessor-serials"
LOG = logging.getLogger(__name__)
METRES_PER_TICK = math.pi * hwDef.wheelDiameterMm / (1000 * hwDef.wheelEncoderTicksPerRevolution)


def encoder_delta(current, previous):
    return (current - previous + (1 << 31)) % (1 << 32) - (1 << 31)


def firmware_version():
    digest = hashlib.sha256()
    sources = [FIRMWARE / name for name in ("VERSION", "CMakeLists.txt", "sdkconfig.defaults")]
    sources.extend(path for path in (FIRMWARE / "main").iterdir() if path.is_file())
    for path in sorted(sources):
        name = path.relative_to(FIRMWARE).as_posix()
        digest.update(name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def idf_command(*args, cwd=None, timeout, on_line=None):
    if not (IDF_PATH / "export.sh").is_file():
        raise RuntimeError(f"ESP-IDF is missing at {IDF_PATH}")
    command = ["bash", "-c", 'source "$1/export.sh" >/dev/null || exit; shift; exec "$@"',
               "_", str(IDF_PATH), *map(str, args)]
    if on_line is None:
        result = subprocess.run(command, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            LOG.error("%s failed:\n%s", args[0], result.stdout)
            raise RuntimeError(f"{args[0]} failed. See the RoboHonk server log.")
        return

    deadline = time.monotonic() + timeout
    lines = deque(maxlen=50)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process, DefaultSelector() as selector:
        selector.register(process.stdout, EVENT_READ)
        buffer = b""
        try:
            while selector.select(max(0, deadline - time.monotonic())):
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    break
                pieces = re.split(rb"[\r\n\x08]+", buffer + chunk)
                buffer = pieces.pop()
                for piece in pieces:
                    if piece:
                        line = piece.decode(errors="replace").strip()
                        lines.append(line)
                        on_line(line)
                if time.monotonic() >= deadline:
                    break
            if buffer:
                lines.append(buffer.decode(errors="replace").strip())
            try:
                result = process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(f"USB transfer timed out. Last activity: {lines[-1] if lines else 'opening port'}") from error
            if result:
                LOG.error("%s failed:\n%s", args[0], "\n".join(lines))
                detail = next((line for line in reversed(lines) if "fatal error" in line.lower()),
                              lines[-1] if lines else "No response from esptool.")
                raise RuntimeError(detail)
        finally:
            if process.poll() is None:
                process.kill()


def build_firmware(version):
    build = CACHE / "firmware" / version
    marker = build / ".ready"
    build.mkdir(parents=True, exist_ok=True)
    with (build / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker.is_file():
            idf_command(
                "idf.py", "-C", FIRMWARE, "-B", build,
                "-D", f"SDKCONFIG={build / 'sdkconfig'}",
                "-D", f"ROBOHONK_VERSION={version}", "reconfigure", timeout=180,
            )
            # Leave CPU and memory headroom for the camera and Remote SSH.
            idf_command("nice", "-n", "10", "env", "CMAKE_BUILD_PARALLEL_LEVEL=1",
                        "cmake", "--build", build, timeout=600)
            if firmware_version() != version:
                raise RuntimeError("Firmware source changed during compilation. Run the build again.")
            marker.touch()
    return build


def candidates():
    return {
        (port.location, port.serial_number): port
        for port in list_ports.comports()
        if (port.vid, port.pid) == USB_SERIAL_JTAG and port.location
    }


def open_link(port):
    link = serial.Serial(baudrate=115200, timeout=0.1, write_timeout=0.5, exclusive=True)
    link.dtr = False
    link.rts = False
    link.port = port.device
    link.open()
    return link


class CommandRejected(RuntimeError):
    """The firmware received the request and rejected it."""


def exchange(link, command, values=()):
    request_id = secrets.token_hex(4)
    arguments = "".join(f" {value}" for value in values)
    link.write(f"\n{command} {request_id}{arguments}\n".encode("ascii"))
    deadline = time.monotonic() + 0.6
    buffer = bytearray()
    while time.monotonic() < deadline:
        buffer.extend(link.read_until(size=256))
        if not buffer.endswith(b"\n"):
            if len(buffer) >= 256:
                buffer.clear()
            continue
        words = buffer.decode("ascii", errors="replace").split()
        buffer.clear()
        if len(words) == 3 and words[:2] == ["ERROR", request_id]:
            raise CommandRejected(words[2])
        if command == "SERVO" and len(words) in (10, 17) and words[:2] == [command, request_id]:
            servo_id, error, position, voltage, temperature, received, idle = map(int, words[3:10])
            servo = dict(state=words[2], id=servo_id, status=error if error >= 0 else None,
                         position_raw=position if position >= 0 else None,
                         voltage=voltage / 10 if voltage >= 0 else None,
                         temperature_c=temperature if temperature >= 0 else None,
                         rx_bytes=received, idle_level=idle, baud=1000000, gpio=11)
            if len(words) == 17:
                speed, load, fault, moving, goal, current, phase = map(int, words[10:])
                speed_ticks = (-(speed & 0x7fff) if speed & 0x8000 else speed) * (1 if phase & 4 else 50)
                load_units = -(load & 0x3ff) if load & 0x400 else load & 0x3ff
                servo.update(speed_deg_s=speed_ticks * 360 / 4096 if speed >= 0 and phase >= 0 else None,
                             load_percent=load_units / 10 if load >= 0 else None,
                             current_a=(current & 0x7fff) * 0.0065 if current >= 0 and phase >= 0 and not phase & 0x20 else None,
                             fault_flags=fault if fault >= 0 else None,
                             moving=bool(moving) if moving >= 0 else None,
                             target_raw=goal if goal >= 0 else None)
            return servo
        if command in ("SERVO_NUDGE", "SERVO_MOVE") and len(words) in (6, 8) and words[:2] == [command, request_id]:
            servo_id, position, goal, status = map(int, words[2:6])
            result = dict(id=servo_id, start=position, target=goal,
                          status=status if status >= 0 else None)
            if len(words) == 8:
                result["speed_register"], result["acceleration_register"] = map(int, words[6:])
            return result
        if command == "MOTION" and len(words) == 10 and words[:2] == [command, request_id]:
            left, right, left_invalid, right_invalid, gpio4, gpio5, mapped = map(int, words[2:9])
            return dict(left_ticks=left, right_ticks=right, left_invalid=left_invalid,
                        right_invalid=right_invalid, gpio4_us=gpio4, gpio5_us=gpio5,
                        calibrated=bool(mapped), state=words[9])
        if command == "TOF" and len(words) in (21, 27, 28, 30) and words[:2] == [command, request_id]:
            tof = dict(state=words[2], frames=int(words[3]), age_ms=int(words[4]),
                       distances_mm=[int(value) if value != "-1" else None for value in words[5:21]])
            if len(words) >= 27:
                device, revision, io_error, init_status, int_level, int_edges = map(int, words[21:27])
                tof.update(device_id=f"0x{device:02x}" if device >= 0 else None,
                           revision_id=f"0x{revision:02x}" if revision >= 0 else None,
                           io_error=io_error, init_status=init_status,
                           int_level=int_level if int_level >= 0 else None, int_edges=int_edges)
                if len(words) >= 28 and words[27] != "-":
                    tof["io_step"] = words[27]
                if len(words) == 30:
                    tof["bus_khz"], tof["target_fps"] = map(int, words[28:30])
            return tof
        if command == "I2C" and len(words) == 16 and words[:2] == [command, request_id]:
            count, external_high, address, sda = map(int, words[2:6])
            scans = []
            for index in range(2):
                start = 6 + 5 * index
                attempted, errors, unstable, idle = map(int, words[start:start + 4])
                bitmap = int.from_bytes(bytes.fromhex(words[start + 4]), "little")
                scans.append(dict(sda=1 + index, scl=2 - index, attempted=attempted,
                                  errors=errors, unstable=unstable,
                                  idle_high=[pin for pin in (1, 2) if idle & (1 << (pin - 1))],
                                  addresses=[f"0x{addr:02x}" for addr in range(0x08, 0x78)
                                             if bitmap & (1 << addr)]))
            return dict(scans=scans, count=count, selected_address=f"0x{address:02x}" if address else None,
                        selected_sda=sda or None,
                        external_high=[pin for pin in (1, 2) if external_high & (1 << (pin - 1))])
        if command == "INA226" and len(words) == 13 and words[:2] == [command, request_id]:
            address, age_ms, bus_raw, shunt_raw, sda, pullups, khz, probed, manufacturer, die = map(int, words[3:])
            fresh = words[2] == "reading" and 0 <= age_ms <= 600
            return dict(state=words[2], address=f"0x{address:02x}" if address else None,
                        age_ms=age_ms if age_ms >= 0 else None,
                        bus_voltage=bus_raw * 0.00125 if fresh else None,
                        shunt_microvolts=shunt_raw * 2.5 if fresh else None,
                        shunt_saturated=shunt_raw in (-32768, 32767) if fresh else None,
                        sda=sda or None, bus_khz=khz or None,
                        probed_address=f"0x{probed:02x}" if probed else None,
                        manufacturer_id=f"0x{manufacturer:04x}" if manufacturer >= 0 else None,
                        die_id=f"0x{die:04x}" if die >= 0 else None,
                        external_high=[pin for bit, pin in enumerate((1, 2)) if pullups & (1 << bit)])
        if words == ["ACCEPTED", request_id]:
            return None
        if command == "HELLO":
            if (len(words) == 6 and words[0] == "ROBOHONK" and words[2] == request_id
                    and re.fullmatch(r"[a-f0-9]{16}", words[1])):
                color = words[3:]
                version = words[1]
            else:
                continue
        elif command == "RGB" and len(words) == 5 and words[:2] == ["OK", request_id]:
            color = words[2:]
            version = None
        else:
            continue
        if all(value.isascii() and value.isdecimal() and len(value) <= 3
               and int(value) <= 255 for value in color):
            return version, tuple(map(int, color))
    raise TimeoutError(f"ESP32 did not acknowledge {command}")


class Coprocessor:
    def __init__(self, motor_map=None):
        self.motor_map = motor_map
        self.distance_m = 0.0
        self.pending_command = None
        self.version = firmware_version()
        self.lock = Lock()
        self.pending_event = Event()
        self.pending_rgb = None
        self.approved = False
        self._set_state("offline", "Connect the ESP32-S3-Zero by USB.")
        Thread(target=self._run, name="coprocessor", daemon=True).start()

    def _set_state(self, phase, message, **details):
        with self.lock:
            self.state = {"phase": phase, "message": message,
                          "latest_firmware": self.version, **details}
            if phase != "ready":
                self.pending_rgb = None
                if self.pending_command is not None:
                    self.pending_command[0].set_exception(OSError("Coprocessor disconnected."))
                    self.pending_command = None
                self.pending_event.clear()
            self.approved = False

    def tof_snapshot(self):
        with self.lock:
            return self.state.get("tof"), self.state.get("_tof_received_at")

    def battery_snapshot(self):
        with self.lock:
            received_at = self.state.get("_ina226_received_at")
            if received_at is not None and time.monotonic() - received_at <= 2:
                return self.state["ina226"]
            return None

    def status(self):
        with self.lock:
            return {key: value for key, value in self.state.items() if not key.startswith("_")}

    def set_rgb(self, rgb):
        with self.lock:
            if self.state["phase"] != "ready":
                return False
            self.pending_rgb = rgb
            self.pending_event.set()
            return True

    def command(self, name, *values):
        with self.lock:
            if self.state["phase"] != "ready":
                raise OSError("Coprocessor is not ready.")
            if self.pending_command is not None:
                if name != "STOP":
                    raise CommandRejected("busy")
                self.pending_command[0].set_exception(CommandRejected("stopped"))
            future = Future()
            self.pending_command = (future, name, values)
            self.pending_event.set()
        try:
            return future.result(timeout=1.5)
        except TimeoutError:
            with self.lock:
                if self.pending_command is not None and self.pending_command[0] is future:
                    self.pending_command = None
            raise

    def authorize_install(self, install_id):
        with self.lock:
            if self.state.get("install_id") != install_id or self.approved:
                return False
            self.approved = True
            return True

    @staticmethod
    def _wait_for_port(key, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            port = candidates().get(key)
            if port is not None:
                return port
            time.sleep(0.25)
        raise OSError("ESP32 did not return over USB.")

    def _report_progress(self, progress, message):
        with self.lock:
            self.state.update(progress=progress, message=message)

    def _esptool(self, key, *args, **kwargs):
        port = self._wait_for_port(key)
        idf_command("esptool.py", "--chip", "esp32s3", "--port", port.device,
                    "--baud", FLASH_BAUD, *args, **kwargs)

    def _read_flash(self, key):
        def read_progress(line):
            match = re.fullmatch(r"\d+ \((\d+) %\)", line)
            if match:
                self._report_progress(int(match[1]), "Checking flash for existing firmware or data.")
            elif line.startswith("Chip is"):
                self._report_progress(0, "ESP32-S3 identified. Reading flash over USB.")

        with tempfile.TemporaryDirectory(prefix="robohonk-flash-") as directory:
            dump = Path(directory) / "flash.bin"
            self._esptool(key, "--after", "no_reset", "read_flash", "0", str(FLASH_SIZE), dump,
                          on_line=read_progress, timeout=180)
            data = dump.read_bytes()
            if len(data) != FLASH_SIZE:
                raise RuntimeError("The ESP32 flash check returned an incomplete image.")
            return data.count(255) == FLASH_SIZE

    def _flash(self, key, build):
        image_count = sum(line.startswith("0x") for line in (build / "flash_args").read_text().splitlines())
        if not image_count:
            raise RuntimeError("The firmware build has no flash images.")
        completed = 0

        def write_progress(line):
            nonlocal completed
            match = re.search(r"Writing at .*\((\d+) %\)", line)
            if match:
                progress = min(99, (100 * completed + int(match[1])) // image_count)
                self._report_progress(progress, f"Writing image {completed + 1} of {image_count} over USB.")
            elif line.startswith("Wrote "):
                completed += 1
                self._report_progress(min(99, 100 * completed // image_count),
                                      f"Verifying image {completed} of {image_count}.")
            elif line.startswith("Chip is"):
                self._report_progress(0, "ESP32-S3 identified. Preparing to write flash.")

        self._esptool(key, "write_flash", "@flash_args", cwd=build, on_line=write_progress, timeout=90)

    def _manage(self, key, port):
        self.version = firmware_version()
        self._set_state("checking", "Checking the USB device and its firmware.")
        try:
            with open_link(port) as link:
                installed, _ = exchange(link, "HELLO")
        except TimeoutError:
            installed = None

        if installed != self.version:
            preparation = "Preparing the newer firmware on the Pi."
            serials = (TRUSTED_SERIALS.read_text().lower().split()
                       if TRUSTED_SERIALS.is_file() else ())
            trusted = port.serial_number and port.serial_number.lower() in serials
            if installed is None and trusted:
                preparation = "Preparing firmware for this Pi’s configured ESP32-S3."
            elif installed is None:
                self._set_state("checking", "Connecting to the ESP32-S3 bootloader.")
                if not self._read_flash(key):
                    self._wait_for_port(key)
                    self._set_state("approval", "Existing firmware or data found. Install RoboHonk only on your ESP32-S3-Zero.",
                                    install_id=secrets.token_hex(12))
                    while key in candidates():
                        with self.lock:
                            if self.approved:
                                break
                        time.sleep(0.2)
                    else:
                        return
                    preparation = "Preparing to replace the existing firmware."
                else:
                    preparation = "Blank ESP32-S3 detected. Preparing firmware."
            self._set_state("building", preparation, firmware=installed)
            build = build_firmware(self.version)
            self._set_state("flashing", "Connecting to the ESP32-S3 bootloader.",
                            firmware=installed, progress=0)
            self._flash(key, build)
            self._set_state("restarting", "Flash verified. Waiting for the new firmware to check in.",
                            progress=100)

        connection, rgb = self._connect(key)
        with connection as link:
            if self.motor_map is not None:
                # A service restart can reconnect to firmware still in its neutral cooldown.
                exchange(link, "STOP")
                time.sleep(0.36)
                exchange(link, "MAP", self.motor_map)
            self._set_state("ready", "Firmware up to date.", firmware=self.version,
                            firmware_name=f"RoboHonk Coprocessor v{(FIRMWARE / 'VERSION').read_text().strip()}",
                            device=port.serial_number or port.location, rgb=rgb)
            heartbeat = time.monotonic() + 2
            next_motion_sample = next_tof_sample = next_i2c_sample = next_ina226_sample = 0
            previous_ticks = None
            while key in candidates():
                with self.lock:
                    command = self.pending_command
                    self.pending_command = None
                    target = self.pending_rgb if command is None else None
                    if command is None:
                        self.pending_rgb = None
                        self.pending_event.clear()
                if command is not None:
                    future, name, values = command
                    try:
                        future.set_result(exchange(link, name, values))
                    except CommandRejected as error:
                        future.set_exception(error)
                    except (OSError, ValueError) as error:
                        future.set_exception(OSError(f"USB command {name} failed: {error}"))
                        raise RuntimeError(f"USB command {name} failed: {error}") from error
                    continue
                if target is not None:
                    _, rgb = exchange(link, "RGB", target)
                elif time.monotonic() >= heartbeat:
                    version, rgb = exchange(link, "HELLO")
                    if version != self.version:
                        raise RuntimeError("The coprocessor firmware changed. Reconnect it to check again.")
                elif time.monotonic() >= next_motion_sample:
                    motion = exchange(link, "MOTION")
                    if self.motor_map and motion["calibrated"]:
                        ticks = motion["left_ticks"], motion["right_ticks"]
                        if previous_ticks is not None:
                            left = encoder_delta(ticks[0], previous_ticks[0]) * self.motor_map[3]
                            right = encoder_delta(ticks[1], previous_ticks[1]) * self.motor_map[4]
                            self.distance_m += abs((left + right) / 2) * METRES_PER_TICK
                        previous_ticks = ticks
                        motion["distance_m"] = self.distance_m
                    else:
                        previous_ticks = None
                    with self.lock:
                        self.state["motion"] = motion
                    next_motion_sample = time.monotonic() + 0.20
                    continue
                elif time.monotonic() >= next_tof_sample:
                    tof = exchange(link, "TOF")
                    with self.lock:
                        self.state["tof"] = tof
                        self.state["_tof_received_at"] = time.monotonic()
                    next_tof_sample = time.monotonic() + 0.20
                    continue
                elif time.monotonic() >= next_i2c_sample:
                    scan = exchange(link, "I2C")
                    with self.lock:
                        self.state["tof_bus"] = scan
                    next_i2c_sample = time.monotonic() + 1
                    continue
                elif time.monotonic() >= next_ina226_sample:
                    battery = exchange(link, "INA226")
                    with self.lock:
                        self.state["ina226"] = battery
                        self.state["_ina226_received_at"] = time.monotonic()
                    next_ina226_sample = time.monotonic() + 0.5
                    continue
                else:
                    next_sample = min(heartbeat, next_motion_sample, next_tof_sample,
                                      next_i2c_sample, next_ina226_sample)
                    self.pending_event.wait(max(0, next_sample - time.monotonic()))
                    continue
                with self.lock:
                    self.state["rgb"] = rgb
                heartbeat = time.monotonic() + 2

    def _connect(self, key):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            port = candidates().get(key)
            if port is not None:
                try:
                    link = open_link(port)
                except OSError:
                    time.sleep(0.25)
                    continue
                try:
                    version, rgb = exchange(link, "HELLO")
                    if version == self.version:
                        return link, rgb
                except OSError:
                    pass
                link.close()
            time.sleep(0.25)
        raise OSError("ESP32 did not report the expected firmware after restarting.")

    def _run(self):
        while True:
            ports = candidates()
            if len(ports) == 1:
                key, port = next(iter(ports.items()))
                try:
                    self._manage(key, port)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    LOG.warning("Coprocessor on %s: %s", port.device, error)
                    if key in candidates():
                        self._set_state("retrying", f"{error} Retrying over USB.")
                        time.sleep(1)
                        retry_port = candidates().get(key)
                        if retry_port is not None:
                            try:
                                self._manage(key, retry_port)
                            except (OSError, RuntimeError, subprocess.SubprocessError) as retry_error:
                                LOG.warning("Coprocessor retry on %s: %s", retry_port.device, retry_error)
                                self._set_state("error", str(retry_error))
                                while key in candidates():
                                    time.sleep(0.5)
            elif ports:
                self._set_state("multiple", "Connect one ESP32-S3-Zero for this version.")
            else:
                self._set_state("offline", "Connect the ESP32-S3-Zero by USB.")
            time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build RoboHonk firmware on the Pi")
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    print(build_firmware(firmware_version()))
