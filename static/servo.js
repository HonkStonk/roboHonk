"use strict";

const byId = id => document.getElementById(id);
const slider = byId("servo-target");
const speedSelect = byId("servo-speed");
const moveButton = byId("servo-move");
const returnButton = byId("servo-center");
const message = byId("servo-message");
const servoId = 1;
const ticksPerDegree = 4096 / 360;
const maxPosition = 4095;
const benchRange = Number(slider.max);
let origin = null;
let connected = false;
let requesting = false;
let goal = null;
let goalDeadline = 0;
let feedbackRequest;

function angleLabel(angle, precision = 0) {
    const value = Number(angle.toFixed(precision));
    const sign = value > 0 ? "+" : value < 0 ? "−" : "";
    return sign + Math.abs(value).toFixed(precision) + "°";
}

function updateControls() {
    const disabled = !connected || requesting || goal !== null;
    slider.disabled = speedSelect.disabled = moveButton.disabled = returnButton.disabled = disabled;
}

function setConnection(phase, label) {
    const indicator = byId("servo-connection");
    indicator.dataset.phase = phase;
    indicator.textContent = label;
}

async function getJSON(url, options = {}) {
    const response = await fetch(url, {cache: "no-store", signal: AbortSignal.timeout(2000), ...options});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Servo request failed.");
    return data;
}

function useFeedback(data) {
    const position = data.position_raw;
    connected = data.state === "reading" && data.status === 0
        && Number.isInteger(position) && position >= 0 && position <= maxPosition;
    if (connected) {
        setConnection("ready", "Online");
        if (origin === null) {
            origin = position;
            slider.min = Math.max(-benchRange, Math.ceil(-origin / ticksPerDegree));
            slider.max = Math.min(benchRange, Math.floor((maxPosition - origin) / ticksPerDegree));
            byId("servo-target-min").textContent = angleLabel(Number(slider.min));
            byId("servo-target-max").textContent = angleLabel(Number(slider.max));
            message.textContent = "Choose an angle and select Move to target.";
        }
        const angle = (position - origin) / ticksPerDegree;
        const needle = Math.max(-benchRange, Math.min(benchRange, angle));
        byId("servo-needle").style.setProperty("--needle-angle", 60 * needle / benchRange + "deg");
        byId("servo-angle").textContent = angleLabel(angle, 1);
        if (goal !== null && data.moving !== true && Math.abs(position - goal) <= 3) {
            message.textContent = "Target reached at " + angleLabel(angle, 1) + ".";
            goal = null;
        }
    } else {
        setConnection("error", data.state === "servo_error" ? "Servo status " + data.status : "No reply");
        byId("servo-angle").textContent = "—";
    }

    byId("servo-position").textContent = Number.isInteger(position) ? position + " ticks" : "—";
    byId("servo-voltage").textContent = Number.isFinite(data.voltage) ? data.voltage.toFixed(1) + " V" : "—";
    byId("servo-temperature").textContent = Number.isFinite(data.temperature_c) ? data.temperature_c + " °C" : "—";
    byId("servo-current").textContent = Number.isFinite(data.current_a)
        ? data.current_a.toFixed(3) + " A" : "—";
    byId("servo-velocity").textContent = Number.isFinite(data.speed_deg_s)
        ? angleLabel(data.speed_deg_s, 1) + "/s" : "—";
    byId("servo-load").textContent = Number.isFinite(data.load_percent)
        ? data.load_percent.toFixed(1) + "%" : "—";
    byId("servo-moving").textContent = data.moving === true ? "Moving" : data.moving === false ? "Stationary" : "";
}

async function pollFeedback() {
    if (!document.hidden && !requesting) {
        feedbackRequest = getJSON("/servo-bus?id=" + servoId).then(useFeedback, () => useFeedback({}));
        await feedbackRequest;
        if (goal !== null && performance.now() >= goalDeadline) {
            goal = null;
            message.textContent = "Target not verified. Check the live position before trying again.";
        }
        updateControls();
    }
    setTimeout(pollFeedback, goal === null ? 250 : 100);
}

async function moveTo(angle) {
    if (!connected || requesting || goal !== null || origin === null) return;
    requesting = true;
    updateControls();
    const target = origin + Math.round(angle * ticksPerDegree);
    const speed = Number(speedSelect.value);
    try {
        await feedbackRequest;
        if (!connected) throw new Error("Servo feedback is unavailable.");
        const result = await getJSON("/servo-bus/move", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({id: servoId, target, speed}),
        });
        if (result.status > 0) {
            message.textContent = "Servo reported status " + result.status + ". Check live feedback.";
            return;
        }
        goal = result.target;
        const timeoutSpeed = speed || 900;
        goalDeadline = performance.now() + 3000 + Math.abs(result.target - result.start) / timeoutSpeed * 1000;
        message.textContent = result.status === null
            ? "Checking position after the move request."
            : "Moving to " + angleLabel(angle) + "…";
    } catch (error) {
        message.textContent = error.message + " Check live feedback.";
    } finally {
        requesting = false;
        updateControls();
    }
}

function updateTarget() {
    byId("servo-target-value").textContent = angleLabel(Number(slider.value));
}

slider.addEventListener("input", updateTarget);
moveButton.addEventListener("click", () => moveTo(Number(slider.value)));
returnButton.addEventListener("click", () => {
    slider.value = 0;
    updateTarget();
    moveTo(0);
});
pollFeedback();
