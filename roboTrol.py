from concurrent.futures import CancelledError
from threading import Condition, Lock, Thread, Timer

from flask import Flask, Response, render_template, jsonify, request
from picamera2 import Picamera2

# Import the IMX500 helper class and controls
from picamera2.devices.imx500 import IMX500
from libcamera import (
    controls as libcamera_controls,
)  # Import libcamera controls for accessing metadata
import cv2  # Import OpenCV for drawing
import numpy as np  # Import numpy for image manipulation
import io
from PIL import (
    Image,
)  # Still useful for initial frame handling, although we'll use OpenCV drawing
import hwDef
from coprocessor import Coprocessor
from packSensor import packSensor
from servoController import ServoController
import time  # Often useful for timing or delays if needed

app = Flask(__name__)
coprocessor = Coprocessor()

# --- Object Detection Setup ---
# Define the path to the pre-compiled IMX500 MobileNet SSD model
IMX500_MODEL_PATH = (
    "/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"
)
# Define the path to the COCO labels file
# This is where you copied the labels file from the examples
COCO_LABELS_PATH = "/home/mow/vsGit/roboHonk/coco_labels.txt"

# Initialize the IMX500 helper class with the model
# This needs to happen after Picamera2 initialization but before starting the camera
# We will initialize it later in the setup after picam2 config.
imx500 = None

# Load the labels for the COCO dataset
labels = []
try:
    with open(COCO_LABELS_PATH, "r") as f:
        for line in f:
            labels.append(line.strip())
    print(f"Loaded {len(labels)} labels from {COCO_LABELS_PATH}")
except FileNotFoundError:
    print(
        f"Error: Labels file not found at {COCO_LABELS_PATH}. Object labels will not be displayed."
    )
    labels = [f"Class {i}" for i in range(91)]  # Fallback labels

# Confidence threshold for displaying detections
CONFIDENCE_THRESHOLD = 0.5  # You can adjust this value


# Initialize camera, battery, servo, and motors
picam2 = Picamera2()

# Configure Picamera2 for the AI Camera, enabling the IMX500 processing pipeline
# We use the raw configuration to access the full sensor data and metadata
# The IMX500 post-processing is handled by the firmware and driver,
# and the results appear in the metadata.
# Using the preview configuration might still work depending on how the IMX500
# integrates, but raw capture is often used when directly accessing metadata.
# Let's start with your existing preview config and see if the metadata is available.
# If not, we might need to switch to a raw configuration.
config = picam2.create_preview_configuration(
    main={"size": (1920, 1080)},
    # Add the controls to request the CNN output tensor in the metadata
    # The exact control name might vary; check libcamera/picamera2 documentation
    # The documentation you provided mentioned controls::rpi::CnnOutputTensor
    # Let's try accessing it via the metadata object directly.
    # controls={"FrameRate": 60, "rpi.CnnOutputTensor": True}, # This control might not be set directly in config
    controls={"FrameRate": 60},  # Keep your existing controls
    raw={
        "size": (1920, 1080)
    },  # Request raw stream to potentially access more metadata
)
picam2.configure(config)

# Initialize the IMX500 helper after picam2 config
try:
    imx500 = IMX500(IMX500_MODEL_PATH)
    print(f"IMX500 helper initialized with model {IMX500_MODEL_PATH}")
    # It's good practice to set the inference aspect ratio to match the model
    # imx500.set_inference_aspect_ratio(imx500.get_input_size()) # Optional, can help with ROI
except Exception as e:
    print(f"Error initializing IMX500 helper: {e}")
    imx500 = None  # Set to None if initialization fails


picam2.start()

bat = packSensor()
servos = ServoController()

# Initialize motors to stop
left_motor_speed = hwDef.motorStop
right_motor_speed = hwDef.motorStop
servos.leftMotor(left_motor_speed)
servos.rightMotor(right_motor_speed)

# Camera position state
camera_position = 0.5  # Start in middle position (0.0 = down, 1.0 = up)
camera_position_lock = Lock()
servos.camServo(camera_position)

motor_base_speed = hwDef.motorMinFwd
steering_offset = 0.0
movement_state = "stop"
MAX_MOTOR_SPEED = 1.0
TURN_PULSE_SECONDS = 0.22
motor_lock = Lock()
turn_timer = None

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


def detection_boxes(frame, metadata):
    """Return pixel-space annotations, or None when the sensor sends no inference."""
    outputs = imx500.get_outputs(metadata, add_batch=True)
    if not isinstance(outputs, (tuple, list)) or len(outputs) < 3:
        return None

    boxes, scores, classes = (tensor[0] for tensor in outputs[:3])
    height, width = frame.shape[:2]
    annotations = []
    for (ymin, xmin, ymax, xmax), score, class_id in zip(boxes, scores, classes):
        if score <= CONFIDENCE_THRESHOLD or xmin >= xmax or ymin >= ymax:
            continue
        coords = imx500.convert_inference_coords(
            (xmin, ymin, xmax - xmin, ymax - ymin), metadata, picam2
        )
        x, y, w, h = map(int, coords)
        x, y = max(0, x), max(0, y)
        right, bottom = min(x + w, width - 1), min(y + h, height - 1)
        if right <= x or bottom <= y:
            continue
        class_id = int(class_id)
        label = labels[class_id] if 0 <= class_id < len(labels) else f"ClassID_OOB_{class_id}"
        annotations.append((x, y, right, bottom, f"{label}: {score:.2f}"))
    return annotations


class CameraStream:
    """Capture and annotate once, then publish the newest JPEG for each active size."""
    def __init__(self):
        self.changed = Condition()
        self.viewers = {"full": 0, "compact": 0}
        self.frames = {}
        self.sequence = 0
        Thread(target=self.capture, name="camera-stream", daemon=True).start()

    @staticmethod
    def next_request():
        if not picam2.started:
            picam2.start()
        job = picam2.capture_request(wait=False)
        try:
            return picam2.wait(job, timeout=3)
        except TimeoutError:
            app.logger.warning("No camera frame for 3 seconds. Restarting capture.")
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
                self.changed.wait_for(lambda: any(self.viewers.values()))
                profiles = [name for name, count in self.viewers.items() if count]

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
            if imx500 is not None:
                try:
                    result = detection_boxes(frame, metadata)
                    if result is not None:
                        annotations = result
                        last_inference = now
                except Exception:
                    if now - last_error >= 5:
                        app.logger.exception("Object detection failed")
                        last_error = now

            if now - last_inference <= 0.3:
                for x, y, right, bottom, label in annotations:
                    green = (0, 255, 0)
                    cv2.rectangle(frame, (x, y), (right, bottom), green, 2)
                    cv2.putText(frame, label, (x, max(15, y - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, green, 2)

            encoded = {}
            for profile in profiles:
                if profile == "compact":
                    scaled = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
                    ok, jpeg = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 83])
                else:
                    ok, jpeg = cv2.imencode(".jpg", frame)
                if ok:
                    image = jpeg.tobytes()
                    encoded[profile] = (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(image)).encode() + b"\r\n\r\n" + image + b"\r\n"
                    )
            with self.changed:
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


@app.route("/")
def index():
    """Render the main control page."""
    return render_template("index.html")


@app.route("/battery")
def battery_status():
    """Return the cached battery reading without waiting on the ADC."""
    reading = battery_reading
    if reading is None:
        return jsonify({"error": "Battery reading unavailable"}), 503
    return jsonify(reading)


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


@app.route("/control_motors", methods=["POST"])
def control_motors():
    """Handle requests to control the robot motors."""
    data = request.json
    with motor_lock:
        action = data.get("action")
        momentary = data.get("momentary") is True
        if action == "release_turn" and momentary:
            if turn_timer is None:
                return jsonify(released=False)
            action = "stop"
        return jsonify(apply_motor_action(action, momentary))


def apply_motor_action(action, momentary=False):
    """Apply a drive command while holding motor_lock."""
    global left_motor_speed, right_motor_speed
    global movement_state, steering_offset, motor_base_speed
    global turn_timer

    if turn_timer is not None:
        turn_timer.cancel()
        turn_timer = None
    STEERING_STEP = 0.02
    # Ensure motors stay <= 1.0 when adjusting for steering
    STEERING_LIMIT = MAX_MOTOR_SPEED - hwDef.motorMinFwd

    if action == "forward":
        movement_state = "forward"
        steering_offset = 0.0  # negative = left, positive = right
        motor_base_speed = hwDef.motorMinFwd

    elif action == "backward":
        movement_state = "backward"
        steering_offset = 0.0
        left_motor_speed = hwDef.motorMinBack
        right_motor_speed = hwDef.motorMinBack

    elif action == "stop":
        movement_state = "stop"
        steering_offset = 0.0
        left_motor_speed = hwDef.motorStop
        right_motor_speed = hwDef.motorStop

    elif action == "left":
        if movement_state == "forward":
            steering_offset = max(steering_offset - STEERING_STEP, -STEERING_LIMIT)
        # In-place turning when stopped
        elif movement_state == "stop":
            left_motor_speed = hwDef.motorMinBack
            right_motor_speed = hwDef.motorMinFwd

    elif action == "right":
        if movement_state == "forward":
            steering_offset = min(steering_offset + STEERING_STEP, STEERING_LIMIT)
        # In-place turning when stopped
        elif movement_state == "stop":
            left_motor_speed = hwDef.motorMinFwd
            right_motor_speed = hwDef.motorMinBack

    # Apply differential drive when moving forward
    if movement_state == "forward":
        left_motor_speed = max(
            hwDef.motorMinFwd, min(MAX_MOTOR_SPEED, motor_base_speed + steering_offset)
        )
        right_motor_speed = max(
            hwDef.motorMinFwd, min(MAX_MOTOR_SPEED, motor_base_speed - steering_offset)
        )

    # Update motors - ensure speeds are within acceptable range for your servo controller
    servos.leftMotor(min(left_motor_speed, MAX_MOTOR_SPEED))
    servos.rightMotor(min(right_motor_speed, MAX_MOTOR_SPEED))

    if momentary and action in ("left", "right") and movement_state == "stop":
        def finish_turn():
            with motor_lock:
                if turn_timer is timer:
                    apply_motor_action("stop")

        timer = Timer(TURN_PULSE_SECONDS, finish_turn)
        timer.daemon = True
        turn_timer = timer
        timer.start()

    return {
        "left_motor_speed": left_motor_speed,
        "right_motor_speed": right_motor_speed,
        "steering_offset": steering_offset,
        "movement_state": movement_state,
    }


if __name__ == "__main__":
    # Make sure OpenCV is installed: pip install opencv-python
    # Make sure picamera2 and its dependencies are installed
    # Make sure imx500-all and imx500-tools are installed
    app.run(host="::", port=5000, threaded=True)
