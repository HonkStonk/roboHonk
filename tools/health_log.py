"""Log Pi health during normal robot use with bounded local storage."""

from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen


HEALTH_LOG = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "robohonk/health.jsonl"


def latest_sample(path=HEALTH_LOG, max_age=65):
    """Read the most recent complete, recent record without scanning the log."""
    try:
        with path.open("rb") as log:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
            complete = log.read().rsplit(b"\n", 2)
        if len(complete) < 2:
            return {}
        sample = json.loads(complete[-2])
        age = (datetime.now().astimezone() - datetime.fromisoformat(sample["time"])).total_seconds()
        return sample if 0 <= age <= max_age else {}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def command_output(*args):
    try:
        return subprocess.check_output(args, text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def loopback_status():
    started = time.monotonic()
    try:
        with urlopen("http://127.0.0.1:5000/pi-health", timeout=2) as response:
            status = response.status
    except OSError as error:
        return {"error": str(error)}
    return {"status": status, "first_byte_ms": round((time.monotonic() - started) * 1000, 1)}


def sample():
    wifi = command_output("iw", "dev", "wlan0", "link")
    vmstat = command_output("vmstat", "-w", "1", "2")
    fields = vmstat.splitlines() if vmstat else []
    return {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "temperature": command_output("vcgencmd", "measure_temp"),
        "throttled": command_output("vcgencmd", "get_throttled"),
        "input_voltage": command_output("vcgencmd", "pmic_read_adc", "EXT5V_V"),
        "wifi": [line.strip() for line in wifi.splitlines()
                 if line.strip().startswith(("Connected to", "Not connected", "freq:", "signal:"))]
        if wifi else None,
        "vmstat": dict(zip(fields[1].split(), map(int, fields[-1].split()))) if len(fields) >= 4 else None,
        "http": loopback_status(),
    }


def main():
    HEALTH_LOG.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("robohonk.health")
    logger.addHandler(RotatingFileHandler(HEALTH_LOG, maxBytes=256 * 1024, backupCount=3))
    logger.setLevel(logging.INFO)
    while True:
        logger.info(json.dumps(sample(), separators=(",", ":")))
        time.sleep(20)


if __name__ == "__main__":
    main()
