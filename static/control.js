"use strict";

const byId = id => document.getElementById(id);
const pinout = byId("pinout");
const piHealth = byId("pi-health-dialog");
const batteryDialog = byId("battery-dialog");
let piBootId;
let piPowerAction;
let batteryPending = false;

async function fetchJSON(url, options) {
    const response = await fetch(url, { cache: "no-store", ...options });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed.");
    return data;
}

function post(url, data) {
    return fetchJSON(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data)
    });
}

function batteryNumber(value, places, unit, signed = false) {
    if (!Number.isFinite(value)) return "—";
    const formatted = value.toFixed(places);
    if (Number(formatted) === 0) return (0).toFixed(places) + unit;
    return (signed && value > 0 ? "+" : "") + formatted.replace("-", "−") + unit;
}

function drawBatteryChart(canvas, data, column, places, minimumRange, showZero) {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    const style = getComputedStyle(canvas);
    const muted = style.getPropertyValue("--muted");
    const values = data.history.map(sample => sample[column]).filter(Number.isFinite);
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = muted;
    if (!values.length) {
        ctx.fillText("Waiting for samples", 4, height / 2);
        return;
    }
    if (showZero) values.push(0);
    const low = Math.min(...values);
    const high = Math.max(...values);
    const padding = Math.max(minimumRange - (high - low), (high - low) * 0.1) / 2;
    const top = 9;
    const bottom = height - 9;
    const left = 43;
    const right = width - 5;
    const y = value => bottom - (value - low + padding) / (high - low + 2 * padding) * (bottom - top);
    const mid = showZero ? 0 : (low + high) / 2;
    [top, y(mid), bottom].forEach((lineY, index) => {
        ctx.textBaseline = "middle";
        const label = [high + padding, mid, low - padding][index];
        if (index !== 1 || (lineY - top > 11 && bottom - lineY > 11)) {
            ctx.fillText(batteryNumber(label, places, ""), 0, lineY);
        }
        ctx.beginPath();
        ctx.strokeStyle = showZero && index === 1 ? muted : style.getPropertyValue("--border");
        ctx.moveTo(left, lineY);
        ctx.lineTo(right, lineY);
        ctx.stroke();
    });
    ctx.beginPath();
    ctx.strokeStyle = style.getPropertyValue("--accent");
    ctx.lineWidth = 1.7;
    let previousAge = null;
    let latestPoint = null;
    for (const sample of data.history) {
        const age = sample[0];
        const value = sample[column];
        if (!Number.isFinite(value)) {
            previousAge = null;
            continue;
        }
        const x = right - age / data.history_seconds * (right - left);
        const pointY = y(value);
        if (previousAge === null || previousAge - age > data.max_sample_gap) ctx.moveTo(x, pointY);
        else ctx.lineTo(x, pointY);
        previousAge = age;
        latestPoint = [x, pointY];
    }
    ctx.stroke();
    if (latestPoint) {
        ctx.beginPath();
        ctx.fillStyle = ctx.strokeStyle;
        ctx.arc(...latestPoint, 2.5, 0, Math.PI * 2);
        ctx.fill();
    }
}

function renderBattery(data = {}) {
    const percentage = data.battery_percentage;
    const voltage = batteryNumber(data.battery_voltage, 2, " V");
    const current = batteryNumber(data.battery_current, 2, " A", true);
    const power = batteryNumber(data.battery_power, 1, " W", true);
    const remaining = batteryNumber(data.remaining_wh, 1, " Wh");
    const source = data.source === "ina226" ? "INA226"
        : data.source === "ads1115" ? "ADS1115 · voltage only" : "Battery reading unavailable";
    const powerText = Number.isFinite(data.battery_power)
        ? (Number(data.battery_power.toFixed(1)) === 0 ? "Near zero net power"
            : data.battery_power > 0 ? "Net charging" : "Discharging") : "";
    const details = [source, powerText].filter(Boolean).join(" · ");
    const values = [voltage, current, power, remaining].filter(value => value !== "—");
    const status = Number.isFinite(percentage) ? batteryNumber(percentage, 1, "%") : "Unavailable";
    byId("battery-reading").textContent = status;
    byId("battery-voltage").textContent = values.join("\u2002\u2002");
    byId("battery-level").style.width = (percentage ?? 0) + "%";
    byId("battery").title = details + " · Open battery details";
    byId("battery").setAttribute("aria-label", ["Battery details", status, ...values].join(", "));
    if (!batteryDialog.open) return;
    byId("battery-source").textContent = details;
    byId("battery-detail-voltage").textContent = voltage;
    byId("battery-detail-current").textContent = current;
    byId("battery-detail-power").textContent = power;
    byId("battery-detail-remaining").textContent = remaining;
    byId("battery-detail-capacity").textContent = Number.isFinite(data.nominal_wh)
        ? batteryNumber(data.nominal_wh, 1, " Wh") + " · " + batteryNumber(data.nominal_ah, 1, " Ah") : "—";
    byId("battery-detail-net").textContent = batteryNumber(data.net_wh, 3, " Wh", true);
    const formatEnergy = (wh, ah) => Number.isFinite(wh)
        ? `${batteryNumber(wh, 2, " Wh")} · ${batteryNumber(ah, 3, " Ah")}` : "—";
    byId("battery-estimate").textContent = data.battery_estimate === "rest_and_current"
        ? "Charge estimate tracks measured current from the last stable, low-current voltage."
        : "Charge estimate uses pack voltage until a stable, low-current reading is available.";
    byId("battery-day-charge").textContent = formatEnergy(data.last_24h?.charged_wh, data.last_24h?.charged_ah);
    byId("battery-day-discharge").textContent = formatEnergy(data.last_24h?.discharged_wh, data.last_24h?.discharged_ah);
    byId("battery-total-charge").textContent = formatEnergy(data.lifetime?.charged_wh, data.lifetime?.charged_ah);
    byId("battery-total-discharge").textContent = formatEnergy(data.lifetime?.discharged_wh, data.lifetime?.discharged_ah);
    byId("battery-day-voltage").textContent = Number.isFinite(data.min_voltage_24h)
        ? `${batteryNumber(data.min_voltage_24h, 2, "")}–${batteryNumber(data.max_voltage_24h, 2, " V")}` : "—";
    byId("battery-learned-capacity").textContent = Number.isFinite(data.capacity_ah)
        ? `≈ ${batteryNumber(data.capacity_wh, 1, " Wh")} · ${batteryNumber(data.capacity_ah, 2, " Ah")}` : "Collecting data";
    byId("battery-learning").textContent = data.history_logging === false
        ? "Battery history could not be saved."
        : data.capacity_windows
            ? `Provisional capacity from ${data.capacity_windows} logged interval${data.capacity_windows === 1 ? "" : "s"}.`
            : "Capacity learning needs a meaningful charge change between stable, low-current readings.";
    const history = data.history ? data : { history: [] };
    drawBatteryChart(byId("battery-chart-voltage"), history, 1, 2, 0.20, false);
    drawBatteryChart(byId("battery-chart-current"), history, 2, 2, 0.20, true);
    drawBatteryChart(byId("battery-chart-power"), history, 3, 1, 2, true);
}

async function updateBattery() {
    if (batteryPending) return;
    batteryPending = true;
    try {
        renderBattery(await fetchJSON(batteryDialog.open ? "/battery?history=1" : "/battery"));
    } catch {
        renderBattery();
    } finally {
        batteryPending = false;
    }
}

updateBattery();
setInterval(updateBattery, 1000);

function renderPiHealth(data = {}) {
    const format = (value, places, unit = "") => Number.isFinite(value)
        ? value.toFixed(places) + unit : "—";
    const temperature = format(data.temperature_c, 1, " °C");
    const voltage = format(data.input_voltage, 2, " V");
    byId("pi-temperature").textContent = temperature;
    byId("pi-voltage").textContent = voltage;

    const limits = ["Undervoltage", "CPU frequency capped", "Throttling", "Soft temperature limit"];
    const flags = shift => Number.isInteger(data.throttle_flags)
        ? limits.filter((_, bit) => data.throttle_flags & (1 << (shift + bit))).join(", ") || "None"
        : "—";
    const minutes = Number.isFinite(data.uptime_seconds) ? Math.floor(data.uptime_seconds / 60) : null;
    const signal = data.wifi?.find(line => line.startsWith("signal:"))?.slice(7).trim();
    const frequency = data.wifi?.find(line => line.startsWith("freq:"))?.slice(5).trim();
    const readings = {
        temperature,
        voltage,
        active: flags(0),
        history: flags(16),
        load: format(data.cpu_load?.[0], 2),
        memory: Number.isFinite(data.memory_available_mib) && Number.isFinite(data.memory_total_mib)
            ? `${data.memory_available_mib} MiB of ${data.memory_total_mib} MiB` : "—",
        storage: format(data.disk_free_gib, 1, " GiB"),
        wifi: signal ? [signal, frequency && `${frequency} MHz`].filter(Boolean).join(" · ")
            : data.wifi?.includes("Not connected.") ? "Disconnected" : "—",
        uptime: minutes === null ? "—"
            : `${Math.floor(minutes / 1440)}d ${Math.floor(minutes / 60) % 24}h ${minutes % 60}m`,
        sampled: data.sampled_at ? new Date(data.sampled_at).toLocaleTimeString() : "—"
    };
    for (const [field, value] of Object.entries(readings)) {
        byId(`health-${field}`).textContent = value;
    }
}

async function updatePiHealth() {
    try {
        const health = await fetchJSON("/pi-health");
        if (piPowerAction === "reboot" && piBootId && health.boot_id && piBootId !== health.boot_id) {
            window.location.reload();
            return;
        }
        piBootId = health.boot_id;
        renderPiHealth(health);
    } catch {
        renderPiHealth();
    }
}

updatePiHealth();
setInterval(updatePiHealth, 5000);

const stream = byId("stream");
const compactStream = matchMedia("(pointer: coarse)").matches;
const streamMode = byId("stream-mode");

function connectStream() {
    if (stream.dataset.src) {
        stream.src = stream.dataset.src + (compactStream ? "?size=compact" : "");
    }
}

function showStream() {
    const height = stream.naturalHeight || (compactStream ? stream.dataset.compactHeight : stream.dataset.fullHeight);
    streamMode.textContent = `${height}p @ ${stream.dataset.fps} fps`;
    byId("stream-status").textContent = "Live";
    byId("stream-status").dataset.live = "true";
}

stream.addEventListener("load", showStream);
stream.addEventListener("error", () => {
    streamMode.textContent = "";
    byId("stream-status").textContent = "Unavailable";
    delete byId("stream-status").dataset.live;
    setTimeout(connectStream, 2000);
});
connectStream();

const cameraModel = byId("camera-model");
const cameraModelStatus = byId("camera-model-status");
const uploadProgress = byId("camera-model-progress");
const overlayCanvas = byId("vision-overlay");
const overlayContext = overlayCanvas.getContext("2d");
const showBoxes = byId("show-boxes");
const showTof = byId("show-tof");
let selectingModel = false;
let loadingModel = false;
let overlay = {};

function drawOverlay() {
    const { width, height } = overlayCanvas;
    const context = overlayContext;
    context.clearRect(0, 0, width, height);
    if (loadingModel || selectingModel || byId("stream-status").dataset.live !== "true") return;
    context.font = "600 21px system-ui";
    context.textBaseline = "top";
    function label(text, left, top, color) {
        const labelWidth = context.measureText(text).width + 12;
        const x = Math.max(0, Math.min(left, width - labelWidth));
        const y = Math.max(0, Math.min(top, height - 31));
        context.fillStyle = "rgba(12, 16, 14, .84)";
        context.fillRect(x, y, labelWidth, 30);
        context.fillStyle = color;
        context.fillText(text, x + 6, y + 4);
    }
    if (showTof.checked) {
        context.strokeStyle = "rgba(117, 219, 255, .6)";
        context.lineWidth = 1.5;
        for (const [x, y, right, bottom, mm] of overlay.zones || []) {
            context.strokeRect(x * width, y * height, (right - x) * width, (bottom - y) * height);
            label(`${mm} mm`, x * width + 4, y * height + 4, "#99e4ff");
        }
    }
    if (showBoxes.checked) {
        context.strokeStyle = "#9ff0b2";
        context.lineWidth = 2.5;
        for (const { bounds: [x, y, right, bottom], label: name, mm } of overlay.boxes || []) {
            context.strokeRect(x * width, y * height, (right - x) * width, (bottom - y) * height);
            const distance = showTof.checked && Number.isFinite(mm) ? ` · ~${mm} mm` : "";
            label(name + distance, x * width, y * height - 31, "#9ff0b2");
        }
    }
}

async function pollCameraOverlay() {
    try {
        if (!document.hidden && !loadingModel && !selectingModel && (showBoxes.checked || showTof.checked)
            && byId("stream-status").dataset.live === "true") {
            overlay = await fetchJSON("/camera-overlays");
        } else {
            overlay = {};
        }
    } catch {
        overlay = {};
    } finally {
        drawOverlay();
        setTimeout(pollCameraOverlay, 125);
    }
}
const overlayFeedback = byId("camera-overlay-feedback");
let overlaySave = Promise.resolve();
for (const toggle of [showBoxes, showTof]) {
    toggle.addEventListener("change", () => {
        drawOverlay();
        const settings = { boxes: showBoxes.checked, tof: showTof.checked };
        overlaySave = overlaySave.then(async () => {
            try {
                await post("/camera-overlay-settings", settings);
                overlayFeedback.hidden = true;
            } catch {
                overlayFeedback.textContent = "Could not save overlay settings.";
                overlayFeedback.hidden = false;
            }
        });
    });
}
stream.addEventListener("error", drawOverlay);
pollCameraOverlay();

function showCameraModelMessage(message, loading = false, progress = null) {
    cameraModelStatus.textContent = message;
    byId("camera-model-feedback").hidden = !message;
    uploadProgress.hidden = !loading;
    if (Number.isFinite(progress)) uploadProgress.value = progress;
    else uploadProgress.removeAttribute("value");
}

function renderCameraModel(state) {
    const loading = state.loading;
    if (!cameraModel.options.length) {
        cameraModel.add(new Option("No active model", "", false, false));
        cameraModel.options[0].disabled = true;
        for (const [id, name] of Object.entries(state.models)) {
            cameraModel.add(new Option(name, id));
        }
    }
    cameraModel.value = state.requested || "";
    cameraModel.disabled = loading || state.available === false || cameraModel.options.length < 2;
    loadingModel = loading;
    if (loading) {
        overlay = {};
        drawOverlay();
        const percent = state.progress;
        const message = percent === 100 ? "Starting camera…" :
            Number.isFinite(percent) ? `Uploading model · ${percent}%` : "Preparing model…";
        showCameraModelMessage(state.error || message, !state.error, percent);
    } else {
        showCameraModelMessage(state.error);
    }
}

async function pollCameraModel() {
    try {
        if (selectingModel) return;
        const status = await fetchJSON("/camera-model");
        if (!selectingModel) renderCameraModel(status);
    } catch {
        if (!selectingModel) showCameraModelMessage("Camera model status unavailable.");
    } finally {
        setTimeout(pollCameraModel, loadingModel ? 400 : 2000);
    }
}

cameraModel.addEventListener("change", async () => {
    selectingModel = true;
    cameraModel.disabled = true;
    overlay = {};
    drawOverlay();
    showCameraModelMessage("Preparing model…", true);
    try {
        renderCameraModel(await post("/camera-model", { model: cameraModel.value }));
    } catch (error) {
        showCameraModelMessage(error.message);
    } finally {
        selectingModel = false;
    }
});

pollCameraModel();

const driveStatus = byId("drive-status");
const driveSpeed = byId("drive-speed");
const driveButtons = new Map([...document.querySelectorAll("[data-drive]")]
    .map(button => [button.dataset.drive, button]));
let driveError = "";
let heldDrive = null;
let sentDrive = null;
let driveTimer;
let drivePending = false;
let stopRequested = false;

async function sendDrive(data) {
    const response = await fetch("/control_motors", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
        signal: AbortSignal.timeout(600)
    });
    const result = await response.json();
    if (!response.ok) throw Object.assign(new Error(result.error), { code: result.code });
}

async function updateDrive() {
    clearTimeout(driveTimer);
    if (drivePending) return;
    let delay = 95;
    const intent = heldDrive;
    const stopping = stopRequested || (sentDrive && (sentDrive !== intent || intent.released));
    if (stopping && !stopRequested && sentDrive === intent && intent.released) {
        const remaining = 210 - (performance.now() - intent.startedAt);
        if (remaining > 0) {
            driveTimer = setTimeout(updateDrive, remaining);
            return;
        }
    }
    if (!stopping && !intent) return;
    drivePending = true;
    try {
        if (stopping) {
            stopRequested = false;
            sentDrive = null;
            if (heldDrive === intent && intent?.released) heldDrive = null;
            await sendDrive({ action: "stop" });
        } else {
            const renew = sentDrive === intent;
            await sendDrive({ action: intent.action, speed: intent.speed, hold: true, renew });
            if (!renew) intent.startedAt = performance.now();
            sentDrive = intent;
        }
    } catch (error) {
        if (error.code !== "busy" || stopping) {
            if (heldDrive === intent) {
                if (intent) delete driveButtons.get(intent.action).dataset.active;
                heldDrive = null;
            }
            if (!stopping) stopRequested = true;
            driveError = error.message;
            driveStatus.textContent = driveError;
        }
    } finally {
        drivePending = false;
        if (stopRequested || (!stopping && (heldDrive !== intent || (sentDrive && intent.released)))) delay = 0;
        if (heldDrive || sentDrive || stopRequested) driveTimer = setTimeout(updateDrive, delay);
    }
}

function startDrive(action, owner) {
    if (heldDrive?.owner === owner && !heldDrive.released) return;
    if (heldDrive) delete driveButtons.get(heldDrive.action).dataset.active;
    driveError = "";
    heldDrive = { action, owner, speed: driveSpeed.value, released: false, startedAt: null };
    driveButtons.get(action).dataset.active = "true";
    updateDrive();
}

function releaseDrive(owner) {
    if (heldDrive?.owner !== owner) return;
    delete driveButtons.get(heldDrive.action).dataset.active;
    heldDrive.released = true;
    updateDrive();
}

function stopDrive() {
    if (heldDrive) delete driveButtons.get(heldDrive.action).dataset.active;
    heldDrive = null;
    stopRequested = true;
    updateDrive();
}

function tilt(direction, fine = false) {
    return post("/move_servo", { direction, fine }).catch(console.error);
}

for (const [action, button] of driveButtons) {
    if (action === "stop") {
        button.addEventListener("click", () => { driveError = ""; stopDrive(); });
        continue;
    }
    button.addEventListener("pointerdown", event => {
        if (event.button !== 0 || !event.isPrimary) return;
        button.setPointerCapture(event.pointerId);
        startDrive(action, event.pointerId);
    });
    button.addEventListener("pointerup", event => releaseDrive(event.pointerId));
    for (const type of ["pointercancel", "lostpointercapture"]) {
        button.addEventListener(type, event => {
            if (heldDrive?.owner === event.pointerId && !heldDrive.released) stopDrive();
        });
    }
    button.addEventListener("click", event => {
        if (event.detail === 0) {
            startDrive(action, button);
            releaseDrive(button);
        }
    });
}

const tiltButtons = new Map();
for (const button of document.querySelectorAll("[data-tilt]")) {
    tiltButtons.set(button.dataset.tilt, button);
    button.addEventListener("pointerdown", event => {
        if (event.button !== 0 || !event.isPrimary) return;
        button.setPointerCapture(event.pointerId);
        startTilt(button.dataset.tilt, event.pointerId);
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
        button.addEventListener(type, event => {
            if (tiltOwner === event.pointerId) stopTilt();
        });
    }
    button.addEventListener("click", event => {
        if (event.detail === 0) tilt(button.dataset.tilt, true);
    });
}

const driveKeys = new Map([
    ["ArrowUp", "forward"], ["ArrowDown", "backward"],
    ["ArrowLeft", "left"], ["ArrowRight", "right"], [" ", "stop"]
]);
const tiltKeys = new Map([["w", "up"], ["s", "down"]]);
let tiltOwner = null;
let tiltDirection = null;
let tiltTimer = null;
let tiltPending = false;

function stepTilt() {
    if (tiltPending) return;
    tiltPending = true;
    tilt(tiltDirection, true).finally(() => { tiltPending = false; });
}

function repeatTilt() {
    stepTilt();
    tiltTimer = setTimeout(repeatTilt, 40);
}

function startTilt(direction, owner) {
    if (owner === tiltOwner) return;
    stopTilt();
    tiltOwner = owner;
    tiltDirection = direction;
    tiltButtons.get(direction).dataset.active = "true";
    stepTilt();
    tiltTimer = setTimeout(repeatTilt, 150);
}

function stopTilt() {
    clearTimeout(tiltTimer);
    if (tiltDirection !== null) delete tiltButtons.get(tiltDirection).dataset.active;
    tiltOwner = null;
    tiltDirection = null;
}

function clearKeys() {
    stopTilt();
    if (heldDrive || sentDrive) stopDrive();
}

window.addEventListener("blur", clearKeys);
document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearKeys();
});

byId("open-pinout")?.addEventListener("click", () => {
    clearKeys();
    pinout.showModal();
});

byId("open-pi-health").addEventListener("click", () => {
    clearKeys();
    piHealth.showModal();
    updatePiHealth();
    pollPiBackup();
});

byId("battery").addEventListener("click", () => {
    clearKeys();
    batteryDialog.showModal();
    updateBattery();
});

const backupStart = byId("pi-backup-start");
const backupMessage = byId("pi-backup-status");
const backupProgress = byId("pi-backup-progress");
const backupImages = byId("pi-backup-image");
const backupPath = byId("pi-backup-path");
const windowsBackupFolder = backupPath.value;
let backupPoll;
let startingBackup = false;

function showBackupMessage(message, running = false, percent = null) {
    backupMessage.textContent = running && Number.isFinite(percent) ? `${message} ${percent}%` : message || "";
    backupMessage.hidden = !message;
    backupProgress.hidden = !running;
    if (Number.isFinite(percent)) backupProgress.value = percent;
    else backupProgress.removeAttribute("value");
}

function showBackupPath() {
    backupPath.value = backupImages.value ? windowsBackupFolder + "\\" + backupImages.value : windowsBackupFolder;
}

backupImages.addEventListener("change", showBackupPath);
backupPath.addEventListener("focus", () => backupPath.select());

async function pollPiBackup() {
    clearTimeout(backupPoll);
    if (!piHealth.open || startingBackup) return;
    try {
        const { configured, job, last_backup: last } = await fetchJSON("/pi-backup");
        if (startingBackup) return;
        const date = byId("pi-backup-last");
        date.textContent = last.completed_at ? new Date(last.completed_at).toLocaleString() : "Never";
        date.dateTime = last.completed_at || "";
        const images = last.images || [];
        if (images.join("\n") !== Array.from(backupImages.options, option => option.value).join("\n")) {
            const selected = backupImages.value;
            backupImages.replaceChildren(...images.map(image => new Option(image, image)));
            if (images.includes(selected)) backupImages.value = selected;
            byId("pi-backup-images").hidden = !images.length;
            showBackupPath();
        }
        backupStart.disabled = !configured || job.phase === "running";
        showBackupMessage(configured ? job.message : "NAS credentials need to be set up on the Pi.",
            job.phase === "running", job.percent);
    } catch {
        backupStart.disabled = true;
        showBackupMessage("Backup status unavailable.");
    } finally {
        if (piHealth.open) backupPoll = setTimeout(pollPiBackup, 3000);
    }
}

backupStart.addEventListener("click", async () => {
    startingBackup = true;
    backupStart.disabled = true;
    showBackupMessage("Starting backup…", true);
    try {
        await post("/pi-backup", {});
    } catch (error) {
        showBackupMessage(error.message);
    } finally {
        startingBackup = false;
        clearTimeout(backupPoll);
        backupPoll = setTimeout(pollPiBackup, 2000);
    }
});

const piPowerButtons = piHealth.querySelectorAll("[data-pi-power]");
const piPowerStatus = byId("pi-power-status");
for (const button of piPowerButtons) {
    button.addEventListener("click", async () => {
        const action = button.dataset.piPower;
        const rebooting = action === "reboot";
        const confirmMessage = rebooting ? "Reboot the Pi now?" :
            "Shut down the Pi now? You’ll need to power it on again at the robot.";
        if (piPowerAction || !window.confirm(confirmMessage)) return;
        piPowerAction = action;
        for (const control of piPowerButtons) control.disabled = true;
        piPowerStatus.hidden = false;
        piPowerStatus.textContent = rebooting ? "Requesting reboot…" : "Requesting shutdown…";
        try {
            await post("/pi-power", { action });
            piPowerStatus.textContent = rebooting ? "Reboot requested. Waiting for the Pi to return…" :
                "Shutdown requested. The dashboard will disconnect.";
        } catch (error) {
            piPowerStatus.textContent = error.message;
            piPowerAction = undefined;
            for (const control of piPowerButtons) control.disabled = false;
        }
    });
}

document.addEventListener("keydown", event => {
    if (pinout?.open || piHealth.open || batteryDialog.open || event.altKey || event.ctrlKey || event.metaKey ||
        event.target.closest?.("input, textarea, select, [contenteditable]")) return;

    const key = event.key.toLowerCase();
    if (tiltKeys.has(key)) {
        event.preventDefault();
        if (!event.repeat) startTilt(tiltKeys.get(key), key);
        return;
    }

    const action = driveKeys.get(event.key);
    if (!action || (event.key === " " && event.target.closest?.("button:not([data-drive])"))) return;
    event.preventDefault();
    if (event.repeat) return;
    if (action === "stop") {
        driveError = "";
        stopDrive();
    } else {
        startDrive(action, event.key);
    }
});

document.addEventListener("keyup", event => {
    if (event.key.toLowerCase() === tiltOwner) stopTilt();
    releaseDrive(event.key);
});

const phaseNames = {
    offline: "Offline", checking: "Checking",
    building: "Preparing", flashing: "Uploading", restarting: "Restarting",
    retrying: "Retrying", ready: "Online", approval: "Action needed", multiple: "Multiple USB devices", error: "Error"
};

const rgbControls = byId("rgb-controls");
const installButton = byId("install");
let installId = null;
let pendingInstall = null;
let pendingColor = null;

function rgbMessage(message) {
    byId("rgb-message").textContent = message;
    byId("rgb-message").hidden = !message;
}

function toHex(rgb) {
    return "#" + rgb.map(value => value.toString(16).padStart(2, "0")).join("");
}

const motionLabels = {
    idle: "Ready", stopped: "Stopped", reached: "Target reached", moving: "Moving",
    driving: "Driving", drive_expired: "Drive signal ended",
    settling: "Settling", position_error: "Stopped outside the position tolerance",
    left_stall: "Left wheel stalled", right_stall: "Right wheel stalled",
    left_direction: "Left encoder moved the wrong way",
    right_direction: "Right encoder moved the wrong way", timeout: "Move timed out"
};

let tofRateSample;
let measuredTofFps;

function updateTofRate(tof, firmware) {
    if (tof?.state !== "ranging") {
        tofRateSample = undefined;
        measuredTofFps = undefined;
        return;
    }
    const now = performance.now();
    if (!tofRateSample || tofRateSample.firmware !== firmware || tof.frames < tofRateSample.frames) {
        tofRateSample = { frames: tof.frames, time: now, firmware };
        measuredTofFps = undefined;
    } else if (now - tofRateSample.time >= 2500) {
        const elapsed = now - tofRateSample.time;
        const frames = tof.frames - tofRateSample.frames;
        measuredTofFps = frames > 0 ? Math.round((1000 * frames) / elapsed) : undefined;
        tofRateSample = { frames: tof.frames, time: now, firmware };
    }
}

function displayMotion(state) {
    const motion = state.motion;
    const motionMessage = motion?.calibrated
        ? (motionLabels[motion.state] || motion.state)
        : (motion ? "Wheel calibration needed" : "Coprocessor unavailable");
    driveStatus.textContent = driveError || motionMessage;
    byId("distance-reading").textContent = Number.isFinite(motion?.distance_m)
        ? `Trip ≈ ${motion.distance_m.toFixed(2)} m` : "";
    byId("encoder-reading").textContent = motion
        ? `Left ${motion.left_ticks} ticks · Right ${motion.right_ticks} ticks` : "";
    const tof = state.tof;
    const bus = state.tof_bus;
    updateTofRate(tof, state.firmware);
    const addresses = [...new Set(bus?.scans.flatMap(scan => scan.addresses) ?? [])];
    let message = "";
    if (tof?.state === "ranging") {
        const distances = tof.distances_mm.filter(value => value !== null);
        const reading = tof.age_ms < 0 || tof.age_ms > 300 ? "Reading stale"
            : distances.length ? `${Math.min(...distances)} mm nearest · ${distances.length}/16 zones`
                : "No valid distance";
        const address = bus?.selected_address ? ` (${bus.selected_address})` : "";
        message = `ToF${address} · ${reading}`;
        if (tof.bus_khz) message += ` · ${tof.bus_khz} kHz`;
        const fps = measuredTofFps ?? tof.target_fps;
        if (fps) message += ` · ${fps} fps`;
    } else if (tof) {
        const labels = {
            no_ack: "No I²C response",
            bus_error: "I²C bus error",
            read_error: "Waiting for sensor to recover",
            bad_id: "Unexpected sensor ID",
            id_read_error: "I²C ID read failed",
            init_error: "Sensor initialization failed"
        };
        const status = labels[tof.state] || tof.state.replaceAll("_", " ");
        const scanned = bus?.scans.reduce((sum, scan) => sum + scan.attempted, 0) ?? 0;
        const details = [];
        if (addresses.length) details.push(`Found ${addresses.join(", ")}`);
        else if (scanned) details.push(`${scanned} address probes`);
        if (tof.state === "bus_error" && bus?.scans[0].idle_high.includes(2)
            && !bus.scans[0].idle_high.includes(1)) {
            details.push("SDA held low (GPIO1)");
        }
        if (tof.device_id) details.push(`ID ${tof.device_id}`);
        if (tof.revision_id) details.push(`rev ${tof.revision_id}`);
        if (tof.state === "bad_id" && tof.device_id) details.push("Expected 0xf0 / 0x02");
        if (tof.io_step) details.push(tof.io_step.replaceAll("_", " "));
        if (tof.io_error) details.push(`I²C error 0x${tof.io_error.toString(16)}`);
        if (tof.init_status) details.push(`Driver status ${tof.init_status}`);
        message = ["ToF", status, ...details].join(" · ");
    }
    byId("tof-reading").textContent = message;
}

function displayCoprocessor(state) {
    displayMotion(state);
    byId("coprocessor-phase").textContent = phaseNames[state.phase] || "Offline";
    byId("coprocessor-phase").dataset.phase = state.phase;
    if (byId("coprocessor-message").textContent !== state.message) {
        byId("coprocessor-message").textContent = state.message;
    }
    const progress = byId("flash-progress");
    const hasPercent = Number.isFinite(state.progress);
    byId("firmware-progress").hidden = !hasPercent &&
        !["checking", "building", "flashing", "restarting", "retrying"].includes(state.phase);
    if (hasPercent) progress.value = state.progress;
    else progress.removeAttribute("value");
    byId("flash-percent").textContent = hasPercent ? state.progress + "%" : "";
    const version = byId("firmware-version");
    version.hidden = !state.firmware;
    version.textContent = state.firmware_name
        ? state.firmware_name + " · " + state.firmware.slice(0, 8)
        : state.firmware ? "Firmware " + state.firmware : "";

    installId = state.install_id || null;
    installButton.hidden = !installId;
    installButton.disabled = pendingInstall === installId;
    if (pendingInstall !== installId) pendingInstall = null;

    rgbControls.disabled = state.phase !== "ready";
    const color = state.rgb ? toHex(state.rgb) : "";
    byId("led-dot").style.background = color;
    byId("led-value").textContent = color ? (color === "#000000" ? "Off" : color.toUpperCase()) : "—";

    if (pendingColor && (pendingColor.hex === color || state.phase !== "ready")) {
        rgbMessage(state.phase === "ready" ? "" : "The coprocessor went offline.");
        pendingColor = null;
    } else if (pendingColor && Date.now() >= pendingColor.deadline) {
        rgbMessage("The coprocessor did not confirm the LED color.");
        pendingColor = null;
    }
}

async function pollCoprocessor() {
    try {
        displayCoprocessor(await fetchJSON("/coprocessor"));
    } catch {
        displayCoprocessor({ phase: "offline", message: "Could not reach RoboPi." });
    } finally {
        setTimeout(pollCoprocessor, 250);
    }
}

async function setColor(hex) {
    const request = { hex, deadline: Date.now() + 5000 };
    pendingColor = request;
    rgbMessage("Sending color…");
    const rgb = [1, 3, 5].map(index => parseInt(hex.slice(index, index + 2), 16));
    try {
        await post("/coprocessor/rgb", { rgb });
    } catch (error) {
        if (pendingColor === request) {
            pendingColor = null;
            rgbMessage(error.message);
        }
    }
}

for (const button of rgbControls.querySelectorAll("[data-color]")) {
    button.addEventListener("click", () => setColor(button.dataset.color));
}

installButton.addEventListener("click", async () => {
    if (!installId) return;
    pendingInstall = installId;
    installButton.disabled = true;
    try {
        await post("/coprocessor/install", { install_id: installId });
    } catch (error) {
        pendingInstall = null;
        installButton.disabled = false;
        rgbMessage(error.message);
    }
});

pollCoprocessor();
