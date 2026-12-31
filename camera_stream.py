from concurrent.futures import CancelledError
from fcntl import ioctl
import logging
from multiprocessing.connection import Connection
from os import environ, fsync
from pathlib import Path
import socket
from subprocess import Popen
import sys
from tempfile import NamedTemporaryFile
from threading import Condition, Thread
import time

from camera_ranging import distance_for_box, project_zones

logger = logging.getLogger(__name__)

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
CAMERA_MODEL_PREFERENCE = (
    Path(environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "robohonk" / "camera-model"
)
CONFIDENCE_THRESHOLD = 0.5
COCO_LABELS = Path(__file__).with_name("coco_labels.txt").read_text().splitlines()

# Limit capture work and MJPEG bandwidth on the fanless Pi.
CAMERA_FRAME_RATE = 24
MODEL_START_TIMEOUT = 120
CAMERA_IDLE_TIMEOUT = 15
IMX500_CLEAR_NETWORK = (1 << 31) - 1
MODEL_RESPONSE_TIMEOUT = CAMERA_IDLE_TIMEOUT + MODEL_START_TIMEOUT + 10
CAMERA_STREAM_SIZES = {"full": (1280, 720), "compact": (960, 540)}
FULL_JPEG_QUALITY = 85


def wait_for_camera_idle():
    # IMX500 runtime suspend clears the network buffer on older Pi kernels.
    # Let that finish before the firmware ioctl writes a new buffer.
    for subdevice in sorted(Path("/sys/class/video4linux").glob("v4l-subdev*"),
                            key=lambda path: int(path.name.removeprefix("v4l-subdev"))):
        device = subdevice / "device"
        if (device / "driver").resolve().name != "imx500":
            continue
        power = device / "power"
        # Newer drivers keep a power reference while a network is loaded.
        # The firmware control's reset value releases it before we wait.
        if (power / "runtime_status").read_text().strip() == "active":
            with (Path("/dev") / subdevice.name).open("rb+", buffering=0) as sensor:
                ioctl(sensor, VIDIOC_S_CTRL, v4l2_control(id=NETWORK_FW_FD_CTRL_ID, value=IMX500_CLEAR_NETWORK))
        deadline = time.monotonic() + CAMERA_IDLE_TIMEOUT
        while time.monotonic() < deadline:
            if (power / "control").read_text().strip() == "on":
                return
            if (power / "runtime_status").read_text().strip() == "suspended":
                return
            time.sleep(0.1)
        raise TimeoutError("IMX500 did not finish powering down")


def open_camera(model, on_loading=None):
    wait_for_camera_idle()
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
        # A newly selected network may still be uploading to the sensor.
        first_frame = camera.wait(camera.capture_request(wait=False), timeout=MODEL_START_TIMEOUT)
        first_frame.release()
    except Exception:
        camera.cancel_all_and_flush()
        camera.close()
        raise
    return camera, imx500


def read_camera_model():
    try:
        return CAMERA_MODEL_PREFERENCE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return DEFAULT_CAMERA_MODEL
    except (OSError, UnicodeError):
        logger.exception("Could not read the saved camera model")
        return DEFAULT_CAMERA_MODEL


def save_camera_model(model):
    save_camera_setting(CAMERA_MODEL_PREFERENCE, model + "\n")


def save_camera_setting(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            delete=False) as pending:
        temporary_path = Path(pending.name)
        try:
            pending.write(content)
            pending.flush()
            fsync(pending.fileno())
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)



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


class CameraCapture:
    """Capture and annotate once, then publish the newest JPEG for each active size."""
    def __init__(self):
        self.changed = Condition()
        self.viewers = {"full": 0, "compact": 0}
        self.frames = {}
        self.sequence = 0
        self.models = {key: name for key, (name, path) in CAMERA_MODELS.items() if path.is_file()}
        preferred = read_camera_model()
        self.active_model = None
        self.requested_model = preferred if preferred in self.models else DEFAULT_CAMERA_MODEL
        self.load_started_at = time.monotonic()
        self.model_error = None
        self.loading_sensor = None
        self.overlay = None
        self.camera = self.imx500 = None
        self.tof_snapshot = (None, None)
        Thread(target=self.capture, name="camera-stream", daemon=True).start()

    def model_status(self):
        with self.changed:
            loading_sensor = self.loading_sensor
            loading = self.load_started_at is not None
            status = dict(models=self.models, active=self.active_model, requested=self.requested_model,
                          error=self.model_error, progress=None, loading=loading)
            if loading and time.monotonic() - self.load_started_at > MODEL_RESPONSE_TIMEOUT:
                status["error"] = "The camera stopped responding while loading the model."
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

    def select_model(self, model):
        with self.changed:
            if self.load_started_at is not None:
                return False
            self.model_error = None
            if model == self.active_model:
                self.remember_model(model)
            else:
                self.requested_model = model
                self.load_started_at = time.monotonic()
                self.overlay = None
            self.changed.notify_all()
            return True

    def remember_model(self, model):
        try:
            save_camera_model(model)
        except OSError:
            logger.exception("Could not save the selected camera model")
            self.model_error = "The model is active, but its selection could not be saved."

    def change_model(self, model, initial=False):
        previous = self.active_model
        camera, self.camera, self.imx500 = self.camera, None, None
        error = None
        try:
            if camera is not None:
                camera.close()
            self.camera, self.imx500 = open_camera(model, on_loading=self.track_model_upload)
        except Exception:
            logger.exception("AI Camera failed to load model %s", model)
            name = CAMERA_MODELS[model][0]
            with self.changed:
                self.model_error = f"Could not load {name}. Restoring video…"
                self.loading_sensor = None
            fallback = DEFAULT_CAMERA_MODEL if initial and model != DEFAULT_CAMERA_MODEL else previous
            for candidate in dict.fromkeys((fallback, None)):
                with self.changed:
                    self.load_started_at = time.monotonic()
                try:
                    self.camera, self.imx500 = open_camera(candidate)
                except Exception:
                    logger.exception("Could not restore camera with model %s", candidate)
                else:
                    break
            model = candidate
            error = (f"Could not load {name}." if self.camera is not None
                     else f"Could not load {name} or restore video.")
        with self.changed:
            self.model_error = error
            if not initial and error is None:
                self.remember_model(model)
            self.active_model = self.requested_model = model
            self.loading_sensor = None
            self.load_started_at = None

    def next_request(self):
        picam2 = self.camera
        if not picam2.started:
            picam2.start()
        job = picam2.capture_request(wait=False)
        timeout = 3
        try:
            return picam2.wait(job, timeout=timeout)
        except TimeoutError:
            logger.warning("No camera frame for %s seconds. Restarting capture.", timeout)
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
        self.change_model(self.requested_model, initial=True)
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
                logger.exception("Camera capture failed")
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
                        logger.exception("Object detection failed")
                        last_error = now

            tof, received_at = self.tof_snapshot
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


def run_camera(connection):
    camera = CameraCapture()
    sequence = 0
    while True:
        with camera.changed:
            camera.changed.wait_for(lambda: camera.sequence > sequence, timeout=0.2)
            frames = {profile: frame for profile, frame in camera.frames.items() if frame[0] > sequence}
            sequence = camera.sequence
            overlay = camera.overlay
        try:
            connection.send((camera.model_status(), sequence, frames, overlay))
            viewers, snapshot, model = connection.recv()
        except (EOFError, OSError):
            return
        with camera.changed:
            camera.viewers = viewers
            camera.tof_snapshot = snapshot
            if model is not None:
                camera.select_model(model)
            camera.changed.notify_all()


class CameraStream:
    """Relay camera data to the dashboard without invoking libcamera in Flask."""
    def __init__(self, tof_snapshot):
        self.changed = Condition()
        self.viewers = dict.fromkeys(CAMERA_STREAM_SIZES, 0)
        self.frames = {}
        self.sequence = 0
        self.overlay = None
        self.models = {key: name for key, (name, path) in CAMERA_MODELS.items() if path.is_file()}
        preferred = read_camera_model()
        requested = preferred if preferred in self.models else DEFAULT_CAMERA_MODEL
        self.status = dict(models=self.models, active=None, requested=requested,
                           error=None, progress=None, loading=True)
        self.pending_model = None
        self.last_contact = time.monotonic()
        self.worker_exited = False
        parent, child = socket.socketpair()
        with parent, child:
            # A blocked libcamera call can hold the interpreter lock.
            self.worker = Popen([sys.executable, "-u", str(Path(__file__).resolve()), str(child.fileno())],
                                pass_fds=(child.fileno(),))
            connection = Connection(parent.detach())
        Thread(target=self.relay, args=(connection, tof_snapshot), name="camera-relay", daemon=True).start()

    def relay(self, connection, tof_snapshot):
        with connection:
            try:
                while True:
                    status, sequence, frames, overlay = connection.recv()
                    with self.changed:
                        self.last_contact = time.monotonic()
                        self.status = status
                        self.sequence = sequence
                        self.frames.update(frames)
                        self.overlay = overlay
                        model = self.pending_model
                        self.pending_model = None
                        if model is not None:
                            self.status.update(requested=model, loading=True, error=None, progress=None)
                            self.overlay = None
                        viewers = self.viewers.copy()
                        self.changed.notify_all()
                    connection.send((viewers, tof_snapshot(), model))
            except (EOFError, OSError):
                with self.changed:
                    self.worker_exited = True
                    self.overlay = None
                    self.changed.notify_all()
        self.worker.wait()

    def model_status(self):
        with self.changed:
            status = self.status.copy()
            if self.pending_model is not None:
                status.update(requested=self.pending_model, loading=True, error=None, progress=None)
            status["available"] = not self.worker_unavailable()
            if not status["available"]:
                status["error"] = "Camera is unresponsive. Reboot the Pi from Pi health to retry."
            return status

    def worker_unavailable(self):
        timeout = MODEL_RESPONSE_TIMEOUT if self.status["loading"] else 10
        return self.worker_exited or time.monotonic() - self.last_contact > timeout

    def select_model(self, model):
        with self.changed:
            if self.worker_unavailable() or self.status["loading"] or self.pending_model is not None:
                return False
            self.pending_model = model
            self.overlay = None
            return True

    def overlay_status(self):
        with self.changed:
            overlay = self.overlay
        if overlay is None or time.monotonic() - overlay[0] > 0.35:
            return dict(zones=[], boxes=[])
        return overlay[1]

    def subscribe(self, profile):
        with self.changed:
            self.viewers[profile] += 1
            previous = self.sequence
            self.changed.notify_all()
        try:
            while True:
                with self.changed:
                    self.changed.wait_for(
                        lambda: self.worker_unavailable() or self.frames.get(profile, (0, None))[0] > previous,
                        timeout=2,
                    )
                    if self.worker_unavailable():
                        return
                    if self.frames.get(profile, (0, None))[0] <= previous:
                        continue
                    previous, frame = self.frames[profile]
                yield frame
        finally:
            with self.changed:
                self.viewers[profile] -= 1

if __name__ == "__main__":
    import cv2
    from picamera2 import Picamera2
    from picamera2.devices.imx500 import IMX500
    from picamera2.devices.imx500.imx500 import FW_NETWORK_STAGE, NETWORK_FW_FD_CTRL_ID
    from videodev2 import VIDIOC_S_CTRL, v4l2_control

    logging.basicConfig(level=logging.INFO)
    with Connection(int(sys.argv[1])) as channel:
        run_camera(channel)
