"""Log INA226 pack flow and estimate charge from uninterrupted measurements."""

import logging
import os
from pathlib import Path
import sqlite3
from statistics import median

import hwDef
from packSensor import pack_percentage

LOG = logging.getLogger(__name__)
BATTERY_DB = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "robohonk/battery.sqlite3"
NOMINAL_WH = hwDef.batPackNominalVoltage * hwDef.batPackCapacityAh
MAX_SAMPLE_GAP = 2.5
REST_SECONDS = 600
REST_CURRENT_A = 0.08
REST_VOLTAGE_SPAN = 0.03
MIN_LEARNING_SPAN = 0.20


def pack_fraction(voltage):
    return min(1.0, max(0.0, pack_percentage(voltage) / 100))


def integrate_flow(before, after, duration_hours):
    """Return positive and negative magnitudes, splitting at a zero crossing."""
    if before * after < 0:
        fraction = abs(before) / (abs(before) + abs(after))
        first = before * duration_hours * fraction / 2
        second = after * duration_hours * (1 - fraction) / 2
        return max(first, second), -min(first, second)
    net = (before + after) * duration_hours / 2
    return max(0.0, net), max(0.0, -net)


class BatteryHistory:
    def __init__(self, path=BATTERY_DB):
        self.path = path
        self.db = None
        self.pending = {}
        self.last_flush = None
        self.log_error = False
        self.session = [0.0] * 5  # seconds, charged Ah, discharged Ah, charged Wh, discharged Wh
        self.lifetime = [0.0] * 5
        self.recent = [0.0] * 5
        self.voltage_range = (None, None)
        self.previous = None
        self.rest = None
        self.rest_anchor = None
        self.capacity_anchor = None
        self.capacity_samples = []
        self.has_flow = False

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=1)
        try:
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS pack_minute (
                    minute INTEGER PRIMARY KEY,
                    seconds REAL, charged_ah REAL, discharged_ah REAL, charged_wh REAL, discharged_wh REAL,
                    min_v REAL, max_v REAL
                )""")
                db.execute("""CREATE TABLE IF NOT EXISTS capacity_window (
                    id INTEGER PRIMARY KEY, sampled_at REAL, span REAL, capacity_ah REAL, capacity_wh REAL
                )""")
            self.lifetime = list(db.execute("""SELECT total(seconds), total(charged_ah), total(discharged_ah),
                total(charged_wh), total(discharged_wh) FROM pack_minute""").fetchone())
            self.capacity_samples = db.execute(
                "SELECT capacity_ah, capacity_wh FROM capacity_window ORDER BY id DESC LIMIT 8").fetchall()
        except sqlite3.Error:
            db.close()
            raise
        self.db = db

    def _flush(self, wall_time):
        try:
            if self.db is None:
                self._open()
            with self.db:
                self.db.executemany("""INSERT INTO pack_minute VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(minute) DO UPDATE SET
                    seconds = seconds + excluded.seconds,
                    charged_ah = charged_ah + excluded.charged_ah,
                    discharged_ah = discharged_ah + excluded.discharged_ah,
                    charged_wh = charged_wh + excluded.charged_wh,
                    discharged_wh = discharged_wh + excluded.discharged_wh,
                    min_v = min(min_v, excluded.min_v), max_v = max(max_v, excluded.max_v)""",
                    [(minute, *row) for minute, row in self.pending.items()])
            for row in self.pending.values():
                for index in range(5):
                    self.lifetime[index] += row[index]
            self.pending.clear()
            row = self.db.execute("""SELECT total(seconds), total(charged_ah), total(discharged_ah),
                total(charged_wh), total(discharged_wh), min(min_v), max(max_v)
                FROM pack_minute WHERE minute BETWEEN ? AND ?""",
                (int(wall_time // 60) - 1439, int(wall_time // 60))).fetchone()
            self.recent, self.voltage_range = row[:5], row[5:]
            self.log_error = False
        except (OSError, sqlite3.Error):
            if not self.log_error:
                LOG.exception("Could not save battery history")
            self.log_error = True

    def _reset_anchors(self):
        self.rest = self.rest_anchor = self.capacity_anchor = None

    def _rest_observation(self, now, wall_time, voltage, current):
        if abs(current) > REST_CURRENT_A:
            self.rest = None
            return
        if self.rest is None:
            self.rest = (now, voltage, voltage)
            return
        since, low, high = self.rest
        low, high = min(low, voltage), max(high, voltage)
        if high - low > REST_VOLTAGE_SPAN:
            self.rest = (now, voltage, voltage)
            return
        self.rest = (since, low, high)
        if now - since < REST_SECONDS:
            return

        _, charged_ah, discharged_ah, charged_wh, discharged_wh = self.session
        fraction = pack_fraction((low + high) / 2)
        net_ah, net_wh = charged_ah - discharged_ah, charged_wh - discharged_wh
        throughput_ah = charged_ah + discharged_ah
        self.rest_anchor = (now, fraction, net_ah)
        if self.capacity_anchor is None:
            self.capacity_anchor = (fraction, net_ah, net_wh, throughput_ah)
            return
        initial_fraction, initial_ah, initial_wh, initial_throughput = self.capacity_anchor
        change = fraction - initial_fraction
        if abs(change) < MIN_LEARNING_SPAN:
            return
        self.capacity_anchor = (fraction, net_ah, net_wh, throughput_ah)
        delta_ah = net_ah - initial_ah
        estimated_ah = delta_ah / change
        estimated_wh = (net_wh - initial_wh) / change
        mono_flow = abs(delta_ah) >= 0.8 * (throughput_ah - initial_throughput)
        if not (mono_flow and 0.5 * hwDef.batPackCapacityAh <= estimated_ah <= 1.5 * hwDef.batPackCapacityAh
                and 0.5 * NOMINAL_WH <= estimated_wh <= 1.5 * NOMINAL_WH):
            return
        if self.db is not None:
            try:
                with self.db:
                    self.db.execute("INSERT INTO capacity_window(sampled_at, span, capacity_ah, capacity_wh) VALUES (?, ?, ?, ?)",
                                    (wall_time, abs(change), estimated_ah, estimated_wh))
            except sqlite3.Error:
                LOG.exception("Could not save battery capacity observation")
                return
        self.capacity_samples = [(estimated_ah, estimated_wh), *self.capacity_samples[:7]]

    def observe(self, now, wall_time, voltage, current):
        valid = current is not None and 5.4 <= voltage <= 8.6
        if valid:
            self.has_flow = True
            watts = voltage * current
            increment = [0.0] * 5
            if self.previous is not None and 0 < now - self.previous[0] <= MAX_SAMPLE_GAP:
                previous_time, previous_current, previous_watts = self.previous
                seconds = now - previous_time
                hours = seconds / 3600
                incoming_ah, outgoing_ah = integrate_flow(previous_current, current, hours)
                incoming_wh, outgoing_wh = integrate_flow(previous_watts, watts, hours)
                increment = [seconds, incoming_ah, outgoing_ah, incoming_wh, outgoing_wh]
            else:
                self._reset_anchors()
            self.previous = (now, current, watts)
            minute = int(wall_time // 60)
            row = self.pending.setdefault(minute, [0.0] * 5 + [voltage, voltage])
            for index in range(5):
                row[index] += increment[index]
                self.session[index] += increment[index]
            row[5], row[6] = min(row[5], voltage), max(row[6], voltage)
            self._rest_observation(now, wall_time, voltage, current)
        else:
            self.previous = None
            self._reset_anchors()

        if self.last_flush is None or now - self.last_flush >= 15:
            self._flush(wall_time)
            self.last_flush = now

        fraction = pack_fraction(voltage) if voltage is not None else None
        method = "voltage" if fraction is not None else None
        capacity_ah = capacity_wh = None
        if self.capacity_samples:
            capacity_ah, capacity_wh = (median(values) for values in zip(*self.capacity_samples))
        if self.rest_anchor is not None and now - self.rest_anchor[0] <= 86400:
            _, anchor_fraction, anchor_ah = self.rest_anchor
            net_ah = self.session[1] - self.session[2]
            effective_ah = capacity_ah if len(self.capacity_samples) >= 2 else hwDef.batPackCapacityAh
            fraction = min(1.0, max(0.0, anchor_fraction + (net_ah - anchor_ah) / effective_ah))
            method = "rest_and_current"
        effective_wh = capacity_wh if len(self.capacity_samples) >= 2 else NOMINAL_WH

        def flow_stats(row):
            return dict(zip(("measured_seconds", "charged_ah", "discharged_ah", "charged_wh", "discharged_wh"), row))

        pending_totals = [sum(row[index] for row in self.pending.values()) for index in range(5)]
        lifetime = [total + pending for total, pending in zip(self.lifetime, pending_totals)]
        today = [total + pending for total, pending in zip(self.recent, pending_totals)]
        return dict(battery_percentage=fraction * 100 if fraction is not None else None,
                    remaining_wh=fraction * effective_wh if fraction is not None else None,
                    net_wh=self.session[3] - self.session[4] if self.has_flow else None,
                    battery_estimate=method, capacity_ah=capacity_ah, capacity_wh=capacity_wh,
                    capacity_windows=len(self.capacity_samples), rest_seconds=round(now - self.rest[0]) if self.rest else 0,
                    history_logging=not self.log_error, lifetime=flow_stats(lifetime), last_24h=flow_stats(today),
                    min_voltage_24h=self.voltage_range[0], max_voltage_24h=self.voltage_range[1])
