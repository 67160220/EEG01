import json
import threading
import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import serial
from flask import Flask, Response, jsonify, render_template_string
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

# ============================================================
# CONFIGURATION
# ============================================================
# Raspberry Pi USB-to-Serial (CH340) is commonly /dev/ttyUSB0.
# Check with: ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
COM_PORT = "/dev/ttyUSB0"
BAUD_RATE = 57600

FS = 512
WINDOW = 512                 # 1 second of EEG
BUFFER_SEC = 4               # keep 4 seconds for stable filtering
SIMULATE_MODE = False        # True = test without TGAM
DEBUG_SERIAL = True

MODEL_PATH = "eeg_emotion_model.joblib"
HOST = "0.0.0.0"             # allow other devices on the same network
PORT = 5000

# ============================================================
# LOAD MODEL
# ============================================================
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURE_COLS = list(bundle["feature_cols"])

if not hasattr(model, "predict_proba"):
    raise RuntimeError(
        "The loaded model does not support predict_proba(). "
        "Use a classifier with predict_proba or update the prediction code."
    )

# ============================================================
# APP STATE
# ============================================================
app = Flask(__name__)

raw_buffer = deque(maxlen=FS * BUFFER_SEC)
latest_wave = deque(maxlen=FS * 2)
history = deque(maxlen=20)

state_lock = threading.Lock()
stop_event = threading.Event()

sim_mode = SIMULATE_MODE
connection_status = "Starting..."
latest_result = {
    "prediction": None,
    "probs": {},
    "dominant_frequency": None,
    "bands": None,
    "timestamp": "--:--:--",
    "error": None,
}
stats = {"Positive": 0, "Negative": 0, "count": 0}

# ============================================================
# SIGNAL PROCESSING AND FEATURE EXTRACTION
# Keep feature names/formulas consistent with model training.
# ============================================================
def filter_eeg(x):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)

    sos = butter(4, [1, 45], btype="bandpass", fs=FS, output="sos")
    x = sosfiltfilt(sos, x)

    b, a = iirnotch(50, Q=30, fs=FS)
    return filtfilt(b, a, x)


def hjorth(x):
    d1 = np.diff(x)
    d2 = np.diff(d1)

    activity = np.var(x)
    v1 = np.var(d1)
    mobility = np.sqrt(v1 / activity) if activity > 0 else 0.0
    mobility_d1 = np.sqrt(np.var(d2) / v1) if v1 > 0 else 0.0
    complexity = mobility_d1 / mobility if mobility > 0 else 0.0
    return activity, mobility, complexity


def extract_features(x):
    x = np.asarray(x, dtype=float)

    features = {
        "mean": np.mean(x),
        "std": np.std(x),
        "variance": np.var(x),
        "rms": np.sqrt(np.mean(x ** 2)),
        "minimum": np.min(x),
        "maximum": np.max(x),
        "peak_to_peak": np.ptp(x),
        "skewness": skew(x),
        "kurtosis": kurtosis(x),
        "zero_crossing_rate": np.mean(x[:-1] * x[1:] < 0),
        "line_length": np.mean(np.abs(np.diff(x))),
    }

    (
        features["hjorth_activity"],
        features["hjorth_mobility"],
        features["hjorth_complexity"],
    ) = hjorth(x)

    freq, psd = welch(x, fs=FS, nperseg=FS, noverlap=FS // 2)
    df = freq[1] - freq[0]

    bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 45),
    }

    total_power = 0.0
    for name, (low, high) in bands.items():
        mask = (freq >= low) & (freq < high)
        power = float(np.sum(psd[mask]) * df)
        features[name + "_power"] = power
        total_power += power

    features["total_band_power"] = total_power

    for name in bands:
        features[name + "_relative_power"] = (
            features[name + "_power"] / total_power if total_power > 0 else 0.0
        )

    mask = (freq >= 1) & (freq <= 45)
    features["dominant_frequency"] = float(freq[mask][np.argmax(psd[mask])])

    return features


# ============================================================
# TGAM PACKET PARSER
# Parses ThinkGear packets and extracts raw EEG (code 0x80).
# ============================================================
def parse_tgam_packets(data, packet_buffer):
    packet_buffer.extend(data)
    samples = []

    while len(packet_buffer) >= 4:
        if packet_buffer[0] != 0xAA or packet_buffer[1] != 0xAA:
            del packet_buffer[0]
            continue

        payload_length = packet_buffer[2]
        if payload_length > 169:
            del packet_buffer[0]
            continue

        total_length = payload_length + 4
        if len(packet_buffer) < total_length:
            break

        payload = packet_buffer[3:3 + payload_length]
        checksum = packet_buffer[3 + payload_length]

        if ((sum(payload) + checksum) & 0xFF) != 0xFF:
            del packet_buffer[0]
            continue

        i = 0
        while i < len(payload):
            code = payload[i]
            i += 1

            if code == 0x55:  # extended code level
                continue

            if code == 0x80:  # raw wave value
                if i >= len(payload):
                    break

                length = payload[i]
                i += 1

                if length == 2 and i + 2 <= len(payload):
                    high = payload[i]
                    low = payload[i + 1]
                    raw_value = (high << 8) | low
                    if raw_value >= 32768:
                        raw_value -= 65536
                    samples.append(raw_value)

                i += length

            elif code < 0x80:  # single-byte value
                i += 1

            else:  # other value with a length byte
                if i >= len(payload):
                    break
                length = payload[i]
                i += 1 + length

        del packet_buffer[:total_length]

    return samples


# ============================================================
# SERIAL / SIMULATION WORKER
# ============================================================
def append_samples(samples):
    with state_lock:
        for value in samples:
            raw_buffer.append(float(value))
            latest_wave.append(float(value))


def serial_worker():
    global connection_status

    packet_buffer = bytearray()
    last_debug_time = 0.0
    sim_time = 0.0

    while not stop_event.is_set():
        if sim_mode:
            with state_lock:
                connection_status = "Simulation Mode (Mock Data)"

            count = 32
            timestamps = np.arange(count) / FS + sim_time
            sim_time += count / FS

            wave = (
                40 * np.sin(2 * np.pi * 10 * timestamps)
                + 20 * np.sin(2 * np.pi * 20 * timestamps)
                + 15 * np.sin(2 * np.pi * 3 * timestamps)
                + np.random.normal(0, 12, count)
            )
            append_samples(wave)
            stop_event.wait(count / FS)
            continue

        device = None
        try:
            with state_lock:
                connection_status = f"Connecting to {COM_PORT}..."

            device = serial.Serial(
                port=COM_PORT,
                baudrate=BAUD_RATE,
                timeout=0.1,
            )

            with state_lock:
                connection_status = f"Connected ({COM_PORT})"

            print(f"[INFO] Connected to {COM_PORT} at {BAUD_RATE} baud.")

            while not stop_event.is_set() and not sim_mode:
                waiting = device.in_waiting
                data = device.read(waiting if waiting else 1)

                if not data:
                    continue

                now = time.time()
                if DEBUG_SERIAL and now - last_debug_time >= 1.0:
                    print(
                        f"[DEBUG] Received {len(data)} bytes | "
                        f"HEX: {data[:12].hex(' ')}"
                    )
                    last_debug_time = now

                samples = parse_tgam_packets(data, packet_buffer)
                if samples:
                    append_samples(samples)

        except serial.SerialException as exc:
            with state_lock:
                connection_status = f"Serial error: {exc}"
            print(f"[SERIAL ERROR] {exc}")
            stop_event.wait(2)

        except Exception as exc:
            with state_lock:
                connection_status = f"Connection error: {exc}"
            print(f"[ERROR] {exc}")
            stop_event.wait(2)

        finally:
            if device is not None and device.is_open:
                device.close()


# ============================================================
# PREDICTION WORKER
# One background worker performs inference; browser clients only
# receive the latest result through Server-Sent Events.
# ============================================================
def prediction_worker():
    while not stop_event.is_set():
        stop_event.wait(1.0)
        if stop_event.is_set():
            break

        with state_lock:
            buffer_copy = np.asarray(raw_buffer, dtype=float).copy()

        if len(buffer_copy) < 2 * WINDOW:
            continue

        if not np.isfinite(buffer_copy).all():
            continue

        try:
            filtered = filter_eeg(buffer_copy)
            window = filtered[-WINDOW:]
            features = extract_features(window)

            feature_frame = pd.DataFrame([features]).reindex(
                columns=FEATURE_COLS,
                fill_value=0,
            )

            prediction = str(model.predict(feature_frame)[0])
            probabilities = model.predict_proba(feature_frame)[0]
            classes = list(model.classes_)

            probability_dict = {
                str(label): round(float(probability) * 100, 1)
                for label, probability in zip(classes, probabilities)
            }

            timestamp = datetime.now().strftime("%H:%M:%S")
            confidence = probability_dict.get(prediction, 0.0)

            result = {
                "prediction": prediction,
                "probs": probability_dict,
                "dominant_frequency": round(
                    float(features["dominant_frequency"]), 1
                ),
                "bands": {
                    "Delta": round(features["delta_relative_power"] * 100, 1),
                    "Theta": round(features["theta_relative_power"] * 100, 1),
                    "Alpha": round(features["alpha_relative_power"] * 100, 1),
                    "Beta": round(features["beta_relative_power"] * 100, 1),
                    "Gamma": round(features["gamma_relative_power"] * 100, 1),
                },
                "timestamp": timestamp,
                "error": None,
            }

            with state_lock:
                stats["count"] += 1
                if prediction in stats:
                    stats[prediction] += 1

                history.appendleft({
                    "time": timestamp,
                    "label": prediction,
                    "confidence": confidence,
                    "dom_freq": result["dominant_frequency"],
                })
                latest_result.update(result)

        except Exception as exc:
            with state_lock:
                latest_result["error"] = str(exc)
            print(f"[PREDICTION ERROR] {exc}")


# ============================================================
# FRONTEND
# ============================================================
HTML = r"""
<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EEG Emotion Real-time Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
:root {
  --bg:#0f172a; --card:#1e293b; --text:#f1f5f9;
  --muted:#94a3b8; --pos:#22c55e; --neg:#ef4444; --accent:#38bdf8;
}
* { box-sizing:border-box; }
body {
  font-family:Arial,Tahoma,sans-serif; background:var(--bg);
  color:var(--text); margin:0; padding:20px;
}
.container { max-width:1100px; margin:auto; }
header {
  display:flex; justify-content:space-between; align-items:center;
  flex-wrap:wrap; gap:12px; margin-bottom:20px;
}
h1 { margin:0; font-size:1.5rem; }
.badge {
  display:inline-block; padding:7px 12px; border-radius:999px;
  font-size:.85rem; background:#334155; margin-bottom:6px;
}
.grid {
  display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr));
  gap:16px; margin-bottom:16px;
}
.card {
  background:var(--card); border-radius:14px; padding:18px;
  box-shadow:0 4px 20px rgba(0,0,0,.2);
}
.label-box { text-align:center; padding:20px 10px; }
.emotion { font-size:2.2rem; font-weight:bold; margin:12px 0; }
.pos { color:var(--pos); } .neg { color:var(--neg); }
.kpi { display:flex; justify-content:space-around; margin-top:16px; }
.kpi div { text-align:center; }
.kpi b { display:block; font-size:1.3rem; }
.controls { display:flex; flex-wrap:wrap; align-items:center; gap:7px; }
button {
  background:#2563eb; color:white; border:0; border-radius:8px;
  padding:9px 13px; cursor:pointer; font-size:.9rem;
}
button.secondary { background:#475569; }
table { width:100%; border-collapse:collapse; font-size:.9rem; }
th,td { padding:9px; border-bottom:1px solid #334155; text-align:left; }
th { color:var(--muted); }
canvas { max-height:240px; }
.muted { color:var(--muted); }
.error { color:#fca5a5; overflow-wrap:anywhere; }
@media(max-width:600px) {
  body { padding:10px; }
  h1 { font-size:1.2rem; }
  .card { padding:13px; }
}
</style>
</head>
<body>
<div class="container">
<header>
  <div>
    <h1>🧠 EEG Emotion Real-time Monitor</h1>
    <small class="muted">Sampling Rate: 512 Hz | Window: 1 second</small>
  </div>
  <div class="controls">
    <span id="status" class="badge">Connecting...</span>
    <button onclick="toggleSim()" id="simBtn">Toggle Simulation</button>
    <button class="secondary" onclick="resetStats()">Reset Statistics</button>
  </div>
</header>

<div class="grid">
  <div class="card label-box">
    <div class="muted">ผลการทำนายล่าสุด (<span id="ts">--:--:--</span>)</div>
    <div id="emotion" class="emotion">WAITING...</div>
    <div class="muted">
      Confidence: <b id="conf">-</b> |
      Dominant Freq: <b id="domFreq">-</b> Hz
    </div>
    <div class="kpi">
      <div><b id="cntPos" class="pos">0</b><small>Positive</small></div>
      <div><b id="cntNeg" class="neg">0</b><small>Negative</small></div>
    </div>
    <p class="muted">Predictions: <b id="total">0</b></p>
    <p id="error" class="error"></p>
  </div>

  <div class="card">
    <h3 style="margin-top:0">สัดส่วนคลื่นสมอง (Relative Band Power %)</h3>
    <canvas id="bandChart"></canvas>
  </div>
</div>

<div class="card" style="margin-bottom:16px">
  <h3 style="margin-top:0">สัญญาณ Raw EEG (Real-time)</h3>
  <canvas id="eegChart"></canvas>
</div>

<div class="card">
  <h3 style="margin-top:0">ประวัติการทำนายล่าสุด</h3>
  <div style="overflow-x:auto">
  <table>
    <thead>
      <tr><th>เวลา</th><th>ผลทำนาย</th><th>Confidence (%)</th><th>Dominant Freq (Hz)</th></tr>
    </thead>
    <tbody id="histBody">
      <tr><td colspan="4" class="muted">กำลังรอข้อมูล...</td></tr>
    </tbody>
  </table>
  </div>
</div>
</div>

<script>
const eegChart = new Chart(document.getElementById('eegChart'), {
  type:'line',
  data:{labels:[],datasets:[{
    label:'Raw EEG',data:[],borderColor:'#38bdf8',
    borderWidth:1.3,pointRadius:0,tension:0.1
  }]},
  options:{
    animation:false,responsive:true,
    scales:{x:{display:false},y:{grid:{color:'#334155'}}},
    plugins:{legend:{display:false}}
  }
});

const bandChart = new Chart(document.getElementById('bandChart'), {
  type:'bar',
  data:{
    labels:['Delta','Theta','Alpha','Beta','Gamma'],
    datasets:[{
      label:'%',data:[0,0,0,0,0],
      backgroundColor:['#6366f1','#8b5cf6','#22c55e','#f59e0b','#ef4444'],
      borderRadius:6
    }]
  },
  options:{
    animation:false,responsive:true,
    scales:{y:{beginAtZero:true,max:100,grid:{color:'#334155'}}},
    plugins:{legend:{display:false}}
  }
});

const evtSource = new EventSource('/stream');

evtSource.onmessage = function(event) {
  const d = JSON.parse(event.data);

  document.getElementById('status').textContent = d.status;
  document.getElementById('cntPos').textContent = d.stats.Positive;
  document.getElementById('cntNeg').textContent = d.stats.Negative;
  document.getElementById('total').textContent = d.stats.count;

  if (d.wave && d.wave.length) {
    eegChart.data.labels = d.wave.map((_,i)=>i);
    eegChart.data.datasets[0].data = d.wave;
    eegChart.update('none');
  }

  if (d.prediction) {
    const emotion = document.getElementById('emotion');
    emotion.textContent = d.prediction;
    emotion.className = 'emotion ' +
      (d.prediction === 'Positive' ? 'pos' :
       d.prediction === 'Negative' ? 'neg' : '');
    document.getElementById('ts').textContent = d.timestamp;
    document.getElementById('domFreq').textContent = d.dominant_frequency;
    document.getElementById('conf').textContent =
      (d.probs[d.prediction] ?? '-') + '%';
  }

  if (d.bands) {
    bandChart.data.datasets[0].data = [
      d.bands.Delta,d.bands.Theta,d.bands.Alpha,d.bands.Beta,d.bands.Gamma
    ];
    bandChart.update('none');
  }

  if (d.history && d.history.length) {
    document.getElementById('histBody').innerHTML = d.history.map(h => {
      const cls = h.label === 'Positive' ? 'pos' :
                  h.label === 'Negative' ? 'neg' : '';
      return `<tr><td>${h.time}</td><td class="${cls}"><b>${h.label}</b></td>
      <td>${h.confidence}%</td><td>${h.dom_freq}</td></tr>`;
    }).join('');
  }

  document.getElementById('error').textContent = d.error || '';
};

evtSource.onerror = function() {
  document.getElementById('status').textContent = 'Stream reconnecting...';
};

async function toggleSim() {
  try {
    const response = await fetch('/toggle_sim',{method:'POST'});
    const data = await response.json();
    document.getElementById('simBtn').textContent =
      data.sim_mode ? 'Use Real Device' : 'Use Simulation';
  } catch (error) {
    alert('Cannot change mode: ' + error);
  }
}

async function resetStats() {
  try {
    await fetch('/reset',{method:'POST'});
  } catch (error) {
    alert('Cannot reset statistics: ' + error);
  }
}
</script>
</body>
</html>
"""

# ============================================================
# SERVER-SENT EVENTS
# ============================================================
def event_stream():
    while not stop_event.is_set():
        with state_lock:
            buffer_wave = list(latest_wave)[::4]
            status = connection_status
            result = dict(latest_result)
            current_stats = dict(stats)
            current_history = list(history)

        payload = {
            "status": status,
            "wave": buffer_wave,
            "stats": current_stats,
            "history": current_history,
            **result,
        }

        yield f"data: {json.dumps(payload)}\n\n"
        time.sleep(1)


# ============================================================
# FLASK ROUTES
# ============================================================
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/stream")
def stream():
    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/toggle_sim", methods=["POST"])
def toggle_sim():
    global sim_mode
    with state_lock:
        sim_mode = not sim_mode
        raw_buffer.clear()
        latest_wave.clear()
        connection_status = (
            "Simulation Mode (Mock Data)" if sim_mode else "Switching to real device..."
        )
        # update module-level status separately below
        globals()["connection_status"] = connection_status

    return jsonify({"sim_mode": sim_mode})


@app.route("/reset", methods=["POST"])
def reset():
    with state_lock:
        stats["Positive"] = 0
        stats["Negative"] = 0
        stats["count"] = 0
        history.clear()
    return jsonify({"ok": True})


# ============================================================
# STARTUP
# ============================================================
if __name__ == "__main__":
    serial_thread = threading.Thread(target=serial_worker, daemon=True)
    prediction_thread = threading.Thread(target=prediction_worker, daemon=True)

    serial_thread.start()
    prediction_thread.start()

    print(f"[INFO] EEG Dashboard: http://127.0.0.1:{PORT}")
    print("[INFO] To open from another device, use the Raspberry Pi IP address.")

    try:
        app.run(
            host=HOST,
            port=PORT,
            debug=False,
            threaded=True,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
    finally:
        stop_event.set()
