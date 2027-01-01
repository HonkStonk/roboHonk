from collections import deque
from pathlib import Path
import json
from os import getloadavg
from shutil import disk_usage
from subprocess import SubprocessError, run
from threading import Event, Lock, Thread

from flask import Flask, Response, render_template, jsonify, request
from battery_history import BatteryHistory, MAX_SAMPLE_GAP, NOMINAL_WH
from camera_stream import CAMERA_FRAME_RATE, CAMERA_MODEL_PREFERENCE, CAMERA_STREAM_SIZES, CameraStream, save_camera_setting
import hwDef
from coprocessor import CommandRejected, Coprocessor
from packSensor import packSensor
from servoController import ServoController
from tools.backup_sd import STATE as BACKUP_STATE, credentials_ready
from tools.health_log import latest_sample
import time

app = Flask(__name__)
power_lock = Lock()
power_requested = Event()
POWER_ACTIONS = {"reboot": "reboot", "shutdown": "poweroff"}
BACKUP_SERVICE = "robohonk-backup.service"
OVERLAY_PREFERENCE = CAMERA_MODEL_PREFERENCE.with_name("camera-overlays.json")
DEFAULT_OVERLAYS = {"boxes": True, "tof": False}
coprocessor = Coprocessor(hwDef.motorMapping)
camera_stream = CameraStream(coprocessor.tof_snapshot)

servos = ServoController()

# Camera position state
camera_position = 0.5
camera_position_lock = Lock()
servos.camServo(camera_position)

DRIVE_RATES = {
    "forward": (360, 360),
    "backward": (-360, -360),
    "left": (-282, 282),
    "right": (282, -282),
}
DRIVE_SPEEDS = {"slow": 250, "normal": 360, "fast": 450}

BATTERY_SAMPLE_INTERVAL = 1.0
BATTERY_FILTER_ALPHA = 0.3
BATTERY_HISTORY_SECONDS = 300
battery_history = deque(maxlen=int(BATTERY_HISTORY_SECONDS / BATTERY_SAMPLE_INTERVAL))
battery_lock = Lock()
battery_reading = None


def read_battery(adc_voltage):
    sample = coprocessor.battery_snapshot()
    if sample is not None and sample["bus_voltage"] is not None:
        voltage = sample["bus_voltage"]
        current = None
        if not sample["shunt_saturated"]:
            current = sample["shunt_microvolts"] * 1e-6 / hwDef.ina226ShuntOhms
        return voltage, current, "ina226"
    return adc_voltage, None, "ads1115" if adc_voltage is not None else None


def sample_battery():
    global battery_reading
    adc = None
    adc_voltage = None
    previous_error = None
    pack_history = BatteryHistory()
    while True:
        try:
            if adc is None:
                adc = packSensor()
            voltage = adc.getPackVoltage()
        except (OSError, ValueError, RuntimeError) as error:
            if str(error) != previous_error:
                app.logger.warning("Battery ADC read failed: %s", error)
            previous_error = str(error)
            adc_voltage = None
        else:
            previous_error = None
            if adc_voltage is None:
                adc_voltage = voltage
            else:
                adc_voltage = (
                    BATTERY_FILTER_ALPHA * voltage
                    + (1 - BATTERY_FILTER_ALPHA) * adc_voltage
                )

        voltage, current, source = read_battery(adc_voltage)
        now = time.monotonic()
        power = voltage * current if current is not None else None
        estimates = pack_history.observe(now, time.time(), voltage, current)
        reading = dict(battery_voltage=voltage,
                       battery_current=current, battery_power=power, source=source,
                       nominal_wh=NOMINAL_WH, nominal_ah=hwDef.batPackCapacityAh, **estimates)
        with battery_lock:
            battery_reading = reading
            battery_history.append((now, voltage, current, power))
        time.sleep(BATTERY_SAMPLE_INTERVAL)


Thread(target=sample_battery, name="battery-sampler", daemon=True).start()


@app.route("/video_feed")
def video_feed():
    profile = "compact" if request.args.get("size") == "compact" else "full"
    return Response(
        camera_stream.subscribe(profile),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/camera-overlays")
def camera_overlays():
    return jsonify(camera_stream.overlay_status())


@app.get("/camera-model")
def camera_model_status():
    return jsonify(camera_stream.model_status())


@app.post("/camera-model")
def select_camera_model():
    data = request.get_json(silent=True)
    model = data.get("model") if isinstance(data, dict) else None
    if not isinstance(model, str) or model not in camera_stream.models:
        return jsonify(error="Choose an installed camera model."), 400
    if not camera_stream.select_model(model):
        return jsonify(error="The camera is already loading a model."), 409
    return jsonify(camera_stream.model_status()), 202


@app.route("/")
def index():
    """Render the main control page."""
    overlays = DEFAULT_OVERLAYS.copy()
    try:
        saved = json.loads(OVERLAY_PREFERENCE.read_text())
        if isinstance(saved, dict):
            overlays.update({key: saved[key] for key in overlays if type(saved.get(key)) is bool})
    except (OSError, ValueError):
        pass
    return render_template("index.html", camera_sizes=CAMERA_STREAM_SIZES,
                           camera_fps=CAMERA_FRAME_RATE, camera_overlays=overlays)


@app.post("/camera-overlay-settings")
def save_camera_overlays():
    if request.headers.get("Origin") != request.host_url.rstrip("/"):
        return jsonify(error="Open the RoboHonk dashboard to save overlay settings."), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or any(type(data.get(key)) is not bool for key in DEFAULT_OVERLAYS):
        return jsonify(error="Invalid overlay settings."), 400
    try:
        save_camera_setting(OVERLAY_PREFERENCE, json.dumps({key: data[key] for key in DEFAULT_OVERLAYS}) + "\n")
    except OSError:
        app.logger.exception("Could not save camera overlay settings")
        return jsonify(error="Could not save overlay settings."), 503
    return jsonify(saved=True)


@app.route("/battery")
def battery_status():
    with battery_lock:
        reading = battery_reading
        if request.args.get("history") == "1":
            now = time.monotonic()
            history = [(now - sampled_at, voltage, current, power)
                       for sampled_at, voltage, current, power in battery_history
                       if now - sampled_at <= BATTERY_HISTORY_SECONDS]
            return jsonify(**(reading or {}), history=history, history_seconds=BATTERY_HISTORY_SECONDS,
                           max_sample_gap=MAX_SAMPLE_GAP)
    if reading is None or reading["battery_voltage"] is None:
        return jsonify(error="Battery reading unavailable"), 503
    return jsonify(reading)


@app.get("/pi-health")
def pi_health():
    try:
        temperature_c = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        temperature_c = None
    sample = latest_sample()
    input_voltage = throttle_flags = None
    try:
        input_voltage = float(sample["input_voltage"].split("=")[-1].removesuffix("V"))
    except (AttributeError, KeyError, ValueError):
        pass
    try:
        throttle_flags = int(sample["throttled"].split("=")[-1], 16)
    except (AttributeError, KeyError, ValueError):
        pass

    boot_id = uptime_seconds = memory_available_mib = memory_total_mib = disk_free_gib = None
    try:
        uptime_seconds = int(float(Path("/proc/uptime").read_text().split()[0]))
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        memory_available_mib = int(memory["MemAvailable"].split()[0]) // 1024
        memory_total_mib = int(memory["MemTotal"].split()[0]) // 1024
        disk_free_gib = round(disk_usage("/").free / (1024 ** 3), 1)
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return jsonify(temperature_c=temperature_c, input_voltage=input_voltage,
                   throttle_flags=throttle_flags, sampled_at=sample.get("time"),
                   wifi=sample.get("wifi"), cpu_load=getloadavg(),
                   boot_id=boot_id, uptime_seconds=uptime_seconds, memory_available_mib=memory_available_mib,
                   memory_total_mib=memory_total_mib, disk_free_gib=disk_free_gib)


@app.post("/pi-power")
def pi_power():
    if request.headers.get("Origin") != request.host_url.rstrip("/"):
        return jsonify(error="Open the RoboHonk dashboard to use the power controls."), 403
    data = request.get_json(silent=True)
    action = data.get("action") if isinstance(data, dict) else None
    if not isinstance(action, str) or action not in POWER_ACTIONS:
        return jsonify(error="Choose Reboot or Shut down."), 400
    with power_lock:
        if power_requested.is_set():
            return jsonify(error="A Pi power action is already underway."), 409
        power_requested.set()
        try:
            coprocessor.command("STOP")
        except (CommandRejected, OSError):
            app.logger.info("Drive stop was unavailable during Pi power request")
        try:
            run(["/usr/bin/sudo", "-n", "/usr/bin/systemctl", "--no-block", POWER_ACTIONS[action]],
                check=True, capture_output=True, timeout=5)
        except (OSError, SubprocessError) as error:
            power_requested.clear()
            app.logger.error("Could not request Pi %s: %s %r", action, error, getattr(error, "stderr", None))
            return jsonify(error="The Pi could not start that power action."), 503
    return jsonify(accepted=True), 202


def read_backup_state(filename):
    try:
        return json.loads((BACKUP_STATE / filename).read_text())
    except (OSError, ValueError):
        return {}


@app.get("/pi-backup")
def pi_backup_status():
    ready = credentials_ready()
    job = read_backup_state("job.json")
    success = read_backup_state("last-success.json")
    running = False
    if ready:
        try:
            result = run(["/usr/bin/systemctl", "is-active", BACKUP_SERVICE],
                         capture_output=True, text=True, timeout=2)
            running = result.stdout.strip() in {"active", "activating", "reloading"}
        except (OSError, SubprocessError):
            app.logger.warning("Could not check the backup service")
    if running and job.get("phase") != "running":
        job = dict(phase="running", message="Starting backup…")
    elif not running and job.get("phase") == "running":
        job = dict(phase="error", message="The last backup was interrupted.")
    return jsonify(configured=ready, job=job, last_backup=success)


@app.post("/pi-backup")
def start_pi_backup():
    if request.headers.get("Origin") != request.host_url.rstrip("/") or not request.is_json:
        return jsonify(error="Open the RoboHonk dashboard to start a backup."), 403
    if not credentials_ready():
        return jsonify(error="Set up the NAS credentials on the Pi first."), 409
    with power_lock:
        if power_requested.is_set():
            return jsonify(error="A Pi power action is underway."), 409
        try:
            run(["/usr/bin/sudo", "-n", "/usr/bin/systemctl", "--no-block", "start", BACKUP_SERVICE],
                check=True, capture_output=True, timeout=5)
        except (OSError, SubprocessError) as error:
            app.logger.error("Could not start SD backup: %s %r", error, getattr(error, "stderr", None))
            return jsonify(error="The Pi could not start the backup service."), 503
    return jsonify(accepted=True), 202


@app.get("/coprocessor")
def coprocessor_status():
    return jsonify(coprocessor.status())


@app.get("/servo")
def servo_page():
    return render_template("servo.html")


@app.get("/servo-bus")
def servo_bus_feedback():
    servo_id = request.args.get("id", "1")
    if not servo_id.isascii() or not servo_id.isdecimal() or len(servo_id) > 3 or int(servo_id) > 253:
        return jsonify(error="Use a servo ID from 0 to 253."), 400
    try:
        return jsonify(coprocessor.command("SERVO", int(servo_id)))
    except (CommandRejected, OSError) as error:
        return jsonify(error=str(error)), 503


@app.post("/servo-bus/nudge")
@app.post("/servo-bus/move")
def servo_bus_move():
    if request.headers.get("Origin") != request.host_url.rstrip("/"):
        return jsonify(error="Use the local dashboard origin for servo moves."), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a servo command."), 400
    servo_id = data.get("id", 1)
    if type(servo_id) is not int or not 0 <= servo_id <= 253:
        return jsonify(error="Use a servo ID from 0 to 253."), 400
    if request.path.endswith("/move"):
        command, value = "SERVO_MOVE", data.get("target")
        if type(value) is not int or not 0 <= value <= 4095:
            return jsonify(error="Use a target from 0 to 4095 encoder ticks."), 400
        speed = data.get("speed", 100)
        if type(speed) is not int or (speed != 0 and (not 100 <= speed <= 900 or speed % 50)):
            return jsonify(error="Use 0 for Max or 100 to 900 in steps of 50 ticks per second."), 400
        arguments = (servo_id, value, speed)
    else:
        command, value = "SERVO_NUDGE", data.get("offset")
        if type(value) is not int or not 1 <= abs(value) <= 24:
            return jsonify(error="Use an offset from −24 to +24 ticks, excluding zero."), 400
        arguments = (servo_id, value)
    if power_requested.is_set():
        return jsonify(error="A Pi power action is underway."), 409
    try:
        return jsonify(coprocessor.command(command, *arguments))
    except CommandRejected as error:
        message = {
            "servo_position_mode": "Could not verify that the servo is in position mode.",
            "servo_position_unavailable": "Could not read the starting position.",
            "servo_phase_unavailable": "Could not verify the servo's speed configuration.",
            "bounds": "The target is outside the servo range or more than 180° from its current position.",
            "busy": "The coprocessor is busy. Try again.",
        }.get(str(error), str(error))
        return jsonify(error=message), 409
    except OSError as error:
        return jsonify(error=str(error)), 503

@app.post("/coprocessor/rgb")
def coprocessor_rgb():
    data = request.get_json(silent=True)
    rgb = data.get("rgb") if isinstance(data, dict) else None
    if (not isinstance(rgb, list) or len(rgb) != 3
            or any(type(value) is not int or not 0 <= value <= 255 for value in rgb)):
        return jsonify(error="Expected three RGB values from 0 to 255."), 400
    if not coprocessor.set_rgb(tuple(rgb)):
        return jsonify(error="Coprocessor is not ready."), 409
    return jsonify(accepted=True), 202


@app.post("/coprocessor/install")
def coprocessor_install():
    data = request.get_json(silent=True)
    install_id = data.get("install_id") if isinstance(data, dict) else None
    if not isinstance(install_id, str) or not coprocessor.authorize_install(install_id):
        return jsonify(error="No firmware installation is waiting for approval."), 409
    return jsonify(accepted=True), 202


@app.route("/move_servo", methods=["POST"])
def move_servo():
    """Handle requests to move the camera servo."""
    global camera_position
    direction = request.json.get("direction")
    step = 0.01 if request.json.get("fine") is True else 0.05
    with camera_position_lock:
        target = camera_position
        if direction == "up":
            target = min(round(camera_position + step, 2), 1.0)
        elif direction == "down":
            target = max(round(camera_position - step, 2), 0.0)
        if target != camera_position:
            servos.camServo(target)
            camera_position = target
        return jsonify({"camera_position": camera_position})


@app.post("/control_motors")
def control_motors():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a drive command."), 400
    action = data.get("action")
    if power_requested.is_set() and action not in ("stop", "release_turn"):
        return jsonify(error="A Pi power action is underway."), 409
    try:
        if action in ("stop", "release_turn"):
            coprocessor.command("STOP")
        elif action == "ticks":
            targets = (data.get("left"), data.get("right"))
            if any(type(value) is not int or abs(value) > 100 for value in targets) or not any(targets):
                return jsonify(error="Send two signed wheel targets from -100 to 100 ticks."), 400
            coprocessor.command("MOVE", *targets)
        elif isinstance(action, str) and action in DRIVE_RATES:
            speed = data.get("speed", "normal")
            if not isinstance(speed, str) or speed not in DRIVE_SPEEDS:
                return jsonify(error="Choose Slow, Normal, or Fast."), 400
            rates = (round(rate * DRIVE_SPEEDS[speed] / DRIVE_SPEEDS["normal"])
                     for rate in DRIVE_RATES[action])
            held = data.get("hold") is True
            coprocessor.command("DRIVE", *rates, 300 if held else 240,
                                int(held and data.get("renew") is True))
        else:
            return jsonify(error="Unknown drive command."), 400
    except CommandRejected as error:
        messages = {
            "busy": "Wait for the current move and neutral pause to finish.",
            "uncalibrated": "Wheel directions and motor pins need calibration.",
            "stopped": "Drive command cancelled.",
            "expired": "Drive signal expired. Release and press again.",
            "left_stall": "Left wheel stalled",
            "right_stall": "Right wheel stalled",
            "left_direction": "Left encoder moved the wrong way",
            "right_direction": "Right encoder moved the wrong way",
        }
        return jsonify(error=messages.get(str(error), str(error)), code=str(error)), 409
    except OSError as error:
        return jsonify(error=str(error)), 503
    return jsonify(accepted=True), 202


if __name__ == "__main__":
    # Make sure OpenCV is installed: pip install opencv-python
    # Make sure picamera2 and its dependencies are installed
    # Make sure imx500-all and imx500-tools are installed
    app.run(host="::", port=5000, threaded=True)
