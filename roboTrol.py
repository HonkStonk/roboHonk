from concurrent.futures import CancelledError
from pathlib import Path
from os import getloadavg
from shutil import disk_usage
from threading import Condition, Lock, Thread

from flask import Flask, Response, render_template, jsonify, request
from picamera2 import Picamera2

from picamera2.devices.imx500 import IMX500
from picamera2.devices.imx500.imx500 import FW_NETWORK_STAGE
from camera_ranging import distance_for_box, project_zones
import cv2
import hwDef
from coprocessor import CommandRejected, Coprocessor
from packSensor import packSensor
from servoController import ServoController
from tools.health_log import latest_sample
import time

app = Flask(__name__)
coprocessor = Coprocessor(hwDef.motorMapping)

MODEL_DIRECTORY = Path("/usr/share/imx500-models")
LOCAL_MODELS = Path.home() / ".local/share/robohonk/models"
CAMERA_MODELS = {
    "mobilenet": ("MobileNet SSD v2", MODEL_DIRECTORY / "imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"),
    "nanodet": ("NanoDet Plus", MODEL_DIRECTORY / "imx500_network_nanodet_plus_416x416_pp.rpk"),
    "yolo11": ("YOLO11n", MODEL_DIRECTORY / "imx500_network_yolo11n_pp.rpk"),
}
if not CAMERA_MODELS["yolo11"][1].is_file():
    CAMERA_MODELS["yolo11"] = ("YOLO11n", LOCAL_MODELS / "imx500_network_yolo11n_pp.rpk")

DEFAULT_CAMERA_MODEL = "mobilenet"
CONFIDENCE_THRESHOLD = 0.5
COCO_LABELS = Path(__file__).with_name("coco_labels.txt").read_text().splitlines()

# Limit capture work and MJPEG bandwidth on the fanless Pi.
CAMERA_FRAME_RATE = 24
MODEL_START_TIMEOUT = 120
CAMERA_STREAM_SIZES = {"full": (1280, 720), "compact": (960, 540)}
FULL_JPEG_QUALITY = 85


def open_camera(model, wait_for_frame=False, on_loading=None):
    imx500 = IMX500(str(CAMERA_MODELS[model][1])) if model is not None else IMX500("")
    if on_loading is not None:
        on_loading(imx500)
    camera = Picamera2(imx500.camera_num)
    try:
        config = camera.create_preview_configuration(
            main={"size": CAMERA_STREAM_SIZES["full"]},
            controls={"FrameRate": CAMERA_FRAME_RATE},
            raw={"size": (1920, 1080)},
        )
        camera.configure(config)
        camera.start()
        if wait_for_frame:
            # A newly selected network may still be uploading to the sensor.
            # Keep the existing MJPEG clients waiting for its first frame.
            first_frame = camera.wait(camera.capture_request(wait=False), timeout=MODEL_START_TIMEOUT)
            first_frame.release()
    except Exception:
        camera.close()
        raise
    return camera, imx500


bat = packSensor()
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

BATTERY_SAMPLE_INTERVAL = 1.0
BATTERY_FILTER_ALPHA = 0.3
battery_reading = None


def sample_battery():
    """Keep the latest filtered voltage and its derived percentage ready for requests."""
    global battery_reading
    filtered_voltage = None
    while True:
        try:
            voltage = bat.getPackVoltage()
        except OSError as error:
            app.logger.warning("Battery ADC read failed: %s", error)
        else:
            if filtered_voltage is None:
                filtered_voltage = voltage
            else:
                filtered_voltage = (
                    BATTERY_FILTER_ALPHA * voltage
                    + (1 - BATTERY_FILTER_ALPHA) * filtered_voltage
                )
            battery_reading = {
                "battery_percentage": bat.getPackSOC(filtered_voltage),
                "battery_voltage": filtered_voltage,
            }
        time.sleep(BATTERY_SAMPLE_INTERVAL)


Thread(target=sample_battery, name="battery-sampler", daemon=True).start()


def detection_boxes(frame, metadata, imx500, camera, model):
    """Return clipped pixel boxes, or None when this frame has no inference."""
    outputs = imx500.get_outputs(metadata, add_batch=True)
    if outputs is None or len(outputs) < 3:
        return None

    boxes, scores, classes = (tensor[0] for tensor in outputs[:3])
    intrinsics = imx500.network_intrinsics
    normalize = model == "yolo11" or (intrinsics and intrinsics.bbox_normalization)
    xy_order = model == "yolo11" or (intrinsics and intrinsics.bbox_order == "xy")
    if normalize:
        input_width, input_height = imx500.get_input_size()
        boxes = boxes / ([input_width, input_height] * 2 if xy_order else [input_height, input_width] * 2)
    if xy_order:
        boxes = boxes[:, [1, 0, 3, 2]]

    labels = (intrinsics.labels if intrinsics else None) or COCO_LABELS
    if model == "yolo11" or (intrinsics and intrinsics.ignore_dash_labels):
        labels = [label for label in labels if label and label != "-"]
    height, width = frame.shape[:2]
    annotations = []
    for box, score, class_id in zip(boxes, scores, classes):
        ymin, xmin, ymax, xmax = box
        if not (score > CONFIDENCE_THRESHOLD and xmin < xmax and ymin < ymax):
            continue
        # Picamera2 accepts normalized y/x corners and returns pixel x/y/width/height.
        x, y, w, h = map(int, imx500.convert_inference_coords(tuple(box), metadata, camera))
        left, top = max(0, x), max(0, y)
        right, bottom = min(x + w, width - 1), min(y + h, height - 1)
        if right <= left or bottom <= top:
            continue
        class_id = int(class_id)
        label = labels[class_id] if 0 <= class_id < len(labels) else f"Class {class_id}"
        annotations.append((left, top, right, bottom, f"{label}: {score:.2f}"))
    return annotations


class CameraStream:
    """Capture and annotate once, then publish the newest JPEG for each active size."""
    def __init__(self):
        self.changed = Condition()
        self.viewers = {"full": 0, "compact": 0}
        self.frames = {}
        self.sequence = 0
        self.models = {key: name for key, (name, path) in CAMERA_MODELS.items() if path.is_file()}
        self.active_model = DEFAULT_CAMERA_MODEL
        self.requested_model = self.active_model
        self.model_error = None
        self.loading_sensor = None
        self.overlay = None
        self.first_capture = True
        try:
            self.camera, self.imx500 = open_camera(self.active_model)
        except Exception:
            app.logger.exception("Could not start the default AI Camera model")
            self.active_model = self.requested_model = None
            self.model_error = "Could not load MobileNet SSD v2."
            self.camera, self.imx500 = open_camera(None)
        Thread(target=self.capture, name="camera-stream", daemon=True).start()

    def model_status(self):
        with self.changed:
            loading_sensor = self.loading_sensor
            status = dict(models=self.models, active=self.active_model, requested=self.requested_model,
                          error=self.model_error, progress=None)
            if loading_sensor is not None:
                # The driver can briefly report the previous upload's counters.
                try:
                    current, total = loading_sensor.get_fw_upload_progress(FW_NETWORK_STAGE)
                    if total and total == CAMERA_MODELS[self.requested_model][1].stat().st_size:
                        status["progress"] = min(100, 100 * current // total)
                except (OSError, ValueError, IndexError):
                    pass
            return status

    def track_model_upload(self, sensor):
        with self.changed:
            self.loading_sensor = sensor

    def overlay_status(self):
        with self.changed:
            overlay = self.overlay
        if overlay is None or time.monotonic() - overlay[0] > 0.35:
            return dict(zones=[], boxes=[])
        return overlay[1]

    def select_model(self, model):
        with self.changed:
            if self.requested_model != self.active_model:
                return False
            self.requested_model = model
            self.model_error = None
            if model != self.active_model:
                self.overlay = None
            self.changed.notify_all()
            return True

    def change_model(self, model):
        previous = self.active_model
        error = None
        try:
            if self.camera is not None:
                self.camera.close()
                self.camera = self.imx500 = None
            self.camera, self.imx500 = open_camera(model, wait_for_frame=True, on_loading=self.track_model_upload)
        except Exception:
            app.logger.exception("AI Camera failed to load model %s", model)
            error = f"Could not load {self.models[model]}."
            model = previous
            try:
                self.camera, self.imx500 = open_camera(previous, wait_for_frame=True)
            except Exception:
                app.logger.exception("Could not restore the previous camera model")
                self.camera = self.imx500 = None
                model = None
        with self.changed:
            self.active_model = self.requested_model = model
            self.loading_sensor = None
            self.model_error = error

    def next_request(self):
        picam2 = self.camera
        if not picam2.started:
            picam2.start()
        job = picam2.capture_request(wait=False)
        timeout = MODEL_START_TIMEOUT if self.first_capture else 3
        self.first_capture = False
        try:
            return picam2.wait(job, timeout=timeout)
        except TimeoutError:
            app.logger.warning("No camera frame for %s seconds. Restarting capture.", timeout)
            picam2.cancel_all_and_flush()
            picam2.stop()
            # A frame can finish as the timeout fires. Return that buffer too.
            try:
                late_frame = picam2.wait(job, timeout=0)
            except (CancelledError, TimeoutError):
                pass
            else:
                late_frame.release()
            picam2.start()
            return None

    def capture(self):
        annotations = []
        last_inference = 0
        last_error = float("-inf")
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.requested_model != self.active_model
                                      or (self.camera is not None and any(self.viewers.values())))
                requested = self.requested_model
                profiles = [name for name, count in self.viewers.items() if count]

            if requested != self.active_model:
                annotations = []
                last_inference = 0
                self.change_model(requested)
                continue

            try:
                request_obj = self.next_request()
                if request_obj is None:
                    annotations = []
                    continue
                try:
                    frame = cv2.cvtColor(request_obj.make_array("main"), cv2.COLOR_RGB2BGR)
                    metadata = request_obj.get_metadata()
                finally:
                    request_obj.release()
            except Exception:
                app.logger.exception("Camera capture failed")
                time.sleep(0.5)
                continue

            now = time.monotonic()
            if self.active_model is not None:
                try:
                    result = detection_boxes(frame, metadata, self.imx500, self.camera, self.active_model)
                    if result is not None:
                        annotations = result
                        last_inference = now
                except Exception:
                    if now - last_error >= 5:
                        app.logger.exception("Object detection failed")
                        last_error = now

            tof, received_at = coprocessor.tof_snapshot()
            crop = metadata.get("ScalerCrop")
            zones = []
            if tof and received_at is not None and crop and tof["state"] == "ranging":
                age = tof["age_ms"]
                if 0 <= age and age / 1000 + now - received_at <= 0.28:
                    zones = project_zones(tof["distances_mm"], crop)
            height, width = frame.shape[:2]
            boxes = []
            if now - last_inference <= 0.3:
                for x, y, right, bottom, label in annotations:
                    bounds = (x / width, y / height, right / width, bottom / height)
                    # Keep the range and its detection close in time.
                    distance = distance_for_box(bounds, zones) if now - last_inference <= 0.12 else None
                    boxes.append(dict(bounds=bounds, label=label, mm=distance))

            encoded = {}
            for profile in profiles:
                if profile == "compact":
                    scaled = cv2.resize(frame, CAMERA_STREAM_SIZES["compact"], interpolation=cv2.INTER_AREA)
                    ok, jpeg = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 83])
                else:
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, FULL_JPEG_QUALITY])
                if ok:
                    image = jpeg.tobytes()
                    encoded[profile] = (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(image)).encode() + b"\r\n\r\n" + image + b"\r\n"
                    )
            with self.changed:
                self.overlay = None if self.requested_model != self.active_model else (now, dict(zones=zones, boxes=boxes))
                self.sequence += 1
                for profile, part in encoded.items():
                    self.frames[profile] = (self.sequence, part)
                self.changed.notify_all()

    def subscribe(self, profile):
        with self.changed:
            self.viewers[profile] += 1
            previous = self.sequence
            self.changed.notify_all()
        try:
            while True:
                with self.changed:
                    self.changed.wait_for(
                        lambda: self.frames.get(profile, (0, None))[0] > previous
                    )
                    previous, frame = self.frames[profile]
                yield frame
        finally:
            with self.changed:
                self.viewers[profile] -= 1


camera_stream = CameraStream()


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
    return render_template("index.html", camera_sizes=CAMERA_STREAM_SIZES, camera_fps=CAMERA_FRAME_RATE)


@app.route("/battery")
def battery_status():
    """Return the cached battery reading without waiting on the ADC."""
    reading = battery_reading
    if reading is None:
        return jsonify({"error": "Battery reading unavailable"}), 503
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

    uptime_seconds = memory_available_mib = memory_total_mib = disk_free_gib = None
    try:
        uptime_seconds = int(float(Path("/proc/uptime").read_text().split()[0]))
        memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        memory_available_mib = int(memory["MemAvailable"].split()[0]) // 1024
        memory_total_mib = int(memory["MemTotal"].split()[0]) // 1024
        disk_free_gib = round(disk_usage("/").free / (1024 ** 3), 1)
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return jsonify(temperature_c=temperature_c, input_voltage=input_voltage,
                   throttle_flags=throttle_flags, sampled_at=sample.get("time"),
                   wifi=sample.get("wifi"), cpu_load=getloadavg(),
                   uptime_seconds=uptime_seconds, memory_available_mib=memory_available_mib,
                   memory_total_mib=memory_total_mib, disk_free_gib=disk_free_gib)


@app.get("/coprocessor")
def coprocessor_status():
    return jsonify(coprocessor.status())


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
    try:
        if action in ("stop", "release_turn"):
            coprocessor.command("STOP")
        elif action == "ticks":
            targets = (data.get("left"), data.get("right"))
            if any(type(value) is not int or abs(value) > 100 for value in targets) or not any(targets):
                return jsonify(error="Send two signed wheel targets from -100 to 100 ticks."), 400
            coprocessor.command("MOVE", *targets)
        elif isinstance(action, str) and action in DRIVE_RATES:
            held = data.get("hold") is True
            coprocessor.command("DRIVE", *DRIVE_RATES[action], 300 if held else 220,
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
