"""Discover and provision one USB-attached RoboHonk coprocessor."""
import argparse
from collections import deque
import fcntl
import hashlib
import logging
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


def firmware_version():
    digest = hashlib.sha256()
    for name in ("VERSION", "CMakeLists.txt", "sdkconfig.defaults", "main/CMakeLists.txt", "main/main.c"):
        digest.update(name.encode() + b"\0" + (FIRMWARE / name).read_bytes())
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
                "-D", f"ROBOHONK_VERSION={version}", "build", timeout=600,
            )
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


def exchange(link, command, rgb=None):
    request_id = secrets.token_hex(4)
    arguments = "" if rgb is None else " " + " ".join(map(str, rgb))
    link.write(f"\n{command} {request_id}{arguments}\n".encode("ascii"))
    deadline = time.monotonic() + 0.6
    buffer = bytearray()
    while time.monotonic() < deadline:
        buffer.extend(link.read_until(size=128))
        if not buffer.endswith(b"\n"):
            if len(buffer) > 128:
                buffer.clear()
            continue
        words = buffer.decode("ascii", errors="replace").split()
        buffer.clear()
        if command == "HELLO":
            if (len(words) == 6 and words[0] == "ROBOHONK" and words[2] == request_id
                    and re.fullmatch(r"[a-f0-9]{16}", words[1])):
                color = words[3:]
                version = words[1]
            else:
                continue
        elif words[:2] == ["ERROR", request_id]:
            raise RuntimeError("The ESP32 could not apply the RGB color.")
        elif len(words) == 5 and words[:2] == ["OK", request_id]:
            color = words[2:]
            version = None
        else:
            continue
        if all(value.isascii() and value.isdecimal() and len(value) <= 3
               and int(value) <= 255 for value in color):
            return version, tuple(map(int, color))
    raise TimeoutError(f"ESP32 did not acknowledge {command}")


class Coprocessor:
    def __init__(self):
        self.version = firmware_version()
        self.lock = Lock()
        self.rgb_pending_event = Event()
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
                self.rgb_pending_event.clear()
            self.approved = False

    def status(self):
        with self.lock:
            return self.state.copy()

    def set_rgb(self, rgb):
        with self.lock:
            if self.state["phase"] != "ready":
                return False
            self.pending_rgb = rgb
            self.rgb_pending_event.set()
            return True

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
            self._set_state("ready", "Firmware up to date.", firmware=self.version,
                            firmware_name=f"RoboHonk Coprocessor v{(FIRMWARE / 'VERSION').read_text().strip()}",
                            device=port.serial_number or port.location, rgb=rgb)
            heartbeat = time.monotonic() + 2
            while key in candidates():
                with self.lock:
                    target = self.pending_rgb
                    self.pending_rgb = None
                    self.rgb_pending_event.clear()
                if target is not None:
                    _, rgb = exchange(link, "RGB", target)
                elif time.monotonic() >= heartbeat:
                    version, rgb = exchange(link, "HELLO")
                    if version != self.version:
                        raise RuntimeError("The coprocessor firmware changed. Reconnect it to check again.")
                else:
                    self.rgb_pending_event.wait(0.5)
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
