"use strict";

const byId = id => document.getElementById(id);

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

async function updateBattery() {
    try {
        const data = await fetchJSON("/battery");
        const percentage = data.battery_percentage;
        byId("battery-reading").textContent = percentage.toFixed(1) + "%";
        byId("battery-voltage").textContent = "(" + data.battery_voltage.toFixed(2) + "V)";
        byId("battery-level").style.width = Math.max(0, Math.min(100, percentage)) + "%";
    } catch {
        byId("battery-reading").textContent = "Unavailable";
        byId("battery-voltage").textContent = "";
        byId("battery-level").style.width = "0";
    }
}

updateBattery();
setInterval(updateBattery, 5000);

const stream = byId("stream");

function showStream() {
    byId("stream-status").textContent = "Live";
    byId("stream-status").dataset.live = "true";
}

stream.addEventListener("load", showStream);
stream.addEventListener("error", () => {
    byId("stream-status").textContent = "Unavailable";
    delete byId("stream-status").dataset.live;
});
if (stream.dataset.src) {
    stream.src = stream.dataset.src + (matchMedia("(pointer: coarse)").matches ? "?size=compact" : "");
}

function drive(action, momentary = false) {
    if (!momentary) stopTurn();
    return post("/control_motors", momentary ? { action, momentary } : { action }).catch(console.error);
}

function tilt(direction, fine = false) {
    return post("/move_servo", { direction, fine }).catch(console.error);
}

const driveButtons = new Map();
let activeTurn = null;
let turnRequest = null;

function stepTurn(turn) {
    if (activeTurn !== turn || turnRequest) return;
    turnRequest = drive(turn.action, true).finally(() => { turnRequest = null; });
}

function stopTurn() {
    if (!activeTurn) return;
    clearInterval(activeTurn.timer);
    delete activeTurn.button.dataset.active;
    activeTurn = null;
}

for (const button of document.querySelectorAll("[data-drive]")) {
    const action = button.dataset.drive;
    driveButtons.set(action, button);
    if (action !== "left" && action !== "right") {
        button.addEventListener("click", () => drive(action));
        continue;
    }

    button.addEventListener("pointerdown", event => {
        if (event.button !== 0 || !event.isPrimary) return;
        stopTurn();
        button.setPointerCapture(event.pointerId);
        const turn = { action, button, pointerId: event.pointerId, started: performance.now() };
        activeTurn = turn;
        button.dataset.active = "true";
        stepTurn(turn);
        turn.timer = setInterval(() => stepTurn(turn), 120);
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
        button.addEventListener(type, async event => {
            if (activeTurn?.pointerId !== event.pointerId) return;
            const held = performance.now() - activeTurn.started >= 220;
            stopTurn();
            if (held || type !== "pointerup") {
                await turnRequest;
                if (!activeTurn) drive("release_turn", true);
            }
        });
    }
    button.addEventListener("click", event => {
        if (event.detail === 0) drive(action, true);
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
const keysPressed = new Set();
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
    stopTurn();
    if ((keysPressed.has("ArrowLeft") || keysPressed.has("ArrowRight")) &&
        !keysPressed.has("ArrowUp") && !keysPressed.has("ArrowDown")) drive("stop");
    for (const key of keysPressed) delete driveButtons.get(driveKeys.get(key)).dataset.active;
    keysPressed.clear();
}

window.addEventListener("blur", clearKeys);
document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearKeys();
});

document.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey ||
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
    if (event.repeat || keysPressed.has(event.key)) return;
    keysPressed.add(event.key);
    driveButtons.get(action).dataset.active = "true";
    drive(action);
});

document.addEventListener("keyup", event => {
    if (event.key.toLowerCase() === tiltOwner) stopTilt();
    if (!keysPressed.delete(event.key)) return;
    delete driveButtons.get(driveKeys.get(event.key)).dataset.active;
    if (["ArrowLeft", "ArrowRight"].includes(event.key) &&
        !keysPressed.has("ArrowUp") && !keysPressed.has("ArrowDown")) drive("stop");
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

function displayCoprocessor(state) {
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
        setTimeout(pollCoprocessor, 500);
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
