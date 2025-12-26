from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
import sqlite3, json, time, base64, os
from collections import deque
import numpy as np
import smtplib
#from email.message import EmailMessage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

app = FastAPI()

DB = "monitor.db"
clients = []
latest = {"status_overall": "OK"}
events = deque(maxlen=80)

# ===================== Thresholds (editable via API) =====================
TH = {
    "temp_warn": 70.0, "temp_fault": 85.0,
    "vib_warn": 1.20,  "vib_fault": 1.50,
    "cur_warn": 10.0,  "cur_fault": 15.0,

    # Trend/FFT rules (good for VFD variable speed)
    "vib_band_warn_mul": 2.0,    # WARN if band energy > 2x baseline
    "vib_band_fault_mul": 4.0,   # FAULT if band energy > 4x baseline
    "temp_slope_warn_c_per_min": 3.0,   # rising temp fast
    "temp_slope_fault_c_per_min": 6.0,
}

# ===================== Email Alerts =====================

ALERT_COOLDOWN_SEC = 60
last_alert_time = {}  # device_id -> last alert timestamp

def send_email_alert(subject: str, body: str):
    #email configuration
    sender_email = "deconkelaart@gmail.com"
    receiver_email = "engihelpproject@gmail.com"
    password = "mfzj qrrz hmto ernj"
    if not sender_email or not password:
        print("EMAIL not configured (set env + recipients)")
        return
        #email configuration
    

    #create the email content
    subject = "Test email"
    body = "This is a fault detected!"

    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = receiver_email
    message["Subject"] = subject

    message.attach(MIMEText(body, "plain"))

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(sender_email, password)
        server.send_message(message)
    print("Email sent successfully!")

# ===================== Database =====================
def init_db():
    con = sqlite3.connect(DB)
    cur = con.cursor()

    cur.execute("""CREATE TABLE IF NOT EXISTS samples(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL,
        device_id TEXT,
        temp_obj REAL,
        temp_amb REAL,
        vib_rms REAL,
        vib_peak REAL,
        vib_crest REAL,
        vib_peak_freq REAL,
        vib_e_0_50 REAL,
        vib_e_50_150 REAL,
        vib_e_150_200 REAL,
        curr_rms REAL,
        status_overall TEXT
    )""")

    cur.execute("""CREATE TABLE IF NOT EXISTS eventlog(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL,
        device_id TEXT,
        severity TEXT,
        message TEXT
    )""")

    # Baseline vibration band energies (per device)
    cur.execute("""CREATE TABLE IF NOT EXISTS vib_baseline(
        device_id TEXT PRIMARY KEY,
        e0_50 REAL,
        e50_150 REAL,
        e150_200 REAL,
        updated_ts REAL
    )""")

    con.commit()
    con.close()

init_db()

# ===================== Helpers =====================
def worst_status(a, b):
    order = {"OK": 0, "WARN": 1, "FAULT": 2}
    return a if order[a] >= order[b] else b

def eval_status(value, warn, fault):
    if value is None:
        return "FAULT"
    if value >= fault:
        return "FAULT"
    if value >= warn:
        return "WARN"
    return "OK"

def vib_fft_features(samples_mg, fs):
    x = np.array(samples_mg, dtype=np.float32) / 1000.0  # mg -> g
    x = x - np.mean(x)

    # window + FFT
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    mag = np.abs(X)
    freqs = np.fft.rfftfreq(len(x), d=1.0/fs)

    # peak frequency ignoring DC
    peak_freq = 0.0
    if len(mag) > 2:
        idx = int(np.argmax(mag[1:]) + 1)
        peak_freq = float(freqs[idx])

    def band_energy(f1, f2):
        idx = np.where((freqs >= f1) & (freqs < f2))[0]
        if len(idx) == 0:
            return 0.0
        return float(np.sum(mag[idx] ** 2))

    return {
        "vib_peak_freq_hz": peak_freq,
        "vib_e_0_50": band_energy(0, 50),
        "vib_e_50_150": band_energy(50, 150),
        "vib_e_150_200": band_energy(150, 200),
    }

def get_baseline(device_id):
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("SELECT e0_50, e50_150, e150_200 FROM vib_baseline WHERE device_id=?", (device_id,))
    row = cur.fetchone()
    con.close()
    if not row:
        return None
    return {"e0_50": row[0], "e50_150": row[1], "e150_200": row[2]}

def upsert_baseline(device_id, e0_50, e50_150, e150_200):
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("""INSERT INTO vib_baseline(device_id, e0_50, e50_150, e150_200, updated_ts)
                   VALUES(?,?,?,?,?)
                   ON CONFLICT(device_id) DO UPDATE SET
                     e0_50=excluded.e0_50,
                     e50_150=excluded.e50_150,
                     e150_200=excluded.e150_200,
                     updated_ts=excluded.updated_ts
                """, (device_id, e0_50, e50_150, e150_200, time.time()))
    con.commit()
    con.close()

# Temperature trend buffer (per device) for slope estimation
temp_hist = {}  # device_id -> deque of (ts, temp_obj)
def temp_slope_c_per_min(device_id, ts, temp_obj):
    if temp_obj is None:
        return None
    dq = temp_hist.setdefault(device_id, deque(maxlen=20))
    dq.append((ts, float(temp_obj)))

    if len(dq) < 6:
        return 0.0

    t0, y0 = dq[0]
    t1, y1 = dq[-1]
    dt = (t1 - t0)
    if dt <= 1.0:
        return 0.0
    slope_c_per_s = (y1 - y0) / dt
    return float(slope_c_per_s * 60.0)

def maybe_log_event(device_id, overall, message):
    if overall == "OK":
        return

    ts = time.time()

    # DB log
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("INSERT INTO eventlog(ts, device_id, severity, message) VALUES(?,?,?,?)",
                (ts, device_id, overall, message))
    con.commit()
    con.close()

    events.appendleft({"ts": ts, "device_id": device_id, "severity": overall, "message": message})

    # Email with cooldown
    last = last_alert_time.get(device_id, 0)
    if ts - last >= ALERT_COOLDOWN_SEC:
        subj = f"[{overall}] Crane Monitor Alert - {device_id}"
        body = message
        send_email_alert(subj, body)
        last_alert_time[device_id] = ts

# ===================== API =====================
@app.get("/thresholds")
def get_thresholds():
    return TH

@app.post("/thresholds")
async def set_thresholds(req: Request):
    data = await req.json()
    for k, v in data.items():
        if k in TH:
            try:
                TH[k] = float(v)
            except:
                pass
    return {"ok": True, "TH": TH}

@app.post("/ingest")
async def ingest(req: Request):
    data = await req.json()

    device_id = data.get("device_id", "UNKNOWN")
    ts = time.time()

    temp_obj = data.get("temp_obj_c")
    temp_amb = data.get("temp_amb_c")
    vib_rms  = data.get("vib_rms_g")
    vib_peak = data.get("vib_peak_g")
    vib_crest = data.get("vib_crest")
    curr_rms = data.get("curr_rms_a")

    # 1) Base threshold checks
    s_temp = eval_status(temp_obj, TH["temp_warn"], TH["temp_fault"])
    s_vib  = eval_status(vib_rms,  TH["vib_warn"],  TH["vib_fault"])
    s_cur  = eval_status(curr_rms, TH["cur_warn"],  TH["cur_fault"])

    overall = "OK"
    overall = worst_status(overall, s_temp)
    overall = worst_status(overall, s_vib)
    overall = worst_status(overall, s_cur)

    # 2) FFT features (server-side)
    vib_peak_freq = None
    e0_50 = e50_150 = e150_200 = None

    vib_b64 = data.get("vib_samples_b64")
    fs = data.get("vib_fs_hz")
    n  = data.get("vib_n")

    if vib_b64 and fs and n:
        raw = base64.b64decode(vib_b64.encode("utf-8"))
        samples = np.frombuffer(raw, dtype=np.int16).tolist()
        feats = vib_fft_features(samples, float(fs))
        vib_peak_freq = feats["vib_peak_freq_hz"]
        e0_50 = feats["vib_e_0_50"]
        e50_150 = feats["vib_e_50_150"]
        e150_200 = feats["vib_e_150_200"]

        # Baseline compare for variable-speed friendly detection
        base = get_baseline(device_id)
        if base is None:
            # first time: set baseline
            upsert_baseline(device_id, e0_50, e50_150, e150_200)
        else:
            # compare ratios
            def ratio(val, b):
                if b is None or b <= 1e-9:
                    return 1.0
                return float(val / b)

            r0 = ratio(e0_50, base["e0_50"])
            r1 = ratio(e50_150, base["e50_150"])
            r2 = ratio(e150_200, base["e150_200"])
            rmax = max(r0, r1, r2)

            if rmax >= TH["vib_band_fault_mul"]:
                overall = worst_status(overall, "FAULT")
            elif rmax >= TH["vib_band_warn_mul"]:
                overall = worst_status(overall, "WARN")

    # 3) Temperature trend rule (fast heating)
    slope = temp_slope_c_per_min(device_id, ts, temp_obj)
    if slope is not None:
        if slope >= TH["temp_slope_fault_c_per_min"]:
            overall = worst_status(overall, "FAULT")
        elif slope >= TH["temp_slope_warn_c_per_min"]:
            overall = worst_status(overall, "WARN")

    # 4) Store sample
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("""INSERT INTO samples(
        ts, device_id, temp_obj, temp_amb,
        vib_rms, vib_peak, vib_crest, vib_peak_freq,
        vib_e_0_50, vib_e_50_150, vib_e_150_200,
        curr_rms, status_overall
    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
        ts, device_id, temp_obj, temp_amb,
        vib_rms, vib_peak, vib_crest, vib_peak_freq,
        e0_50, e50_150, e150_200,
        curr_rms, overall
    ))
    con.commit()
    con.close()

    # 5) Update latest for dashboard
    latest.update({
        "ts": ts,
        "device_id": device_id,
        "temp_obj_c": temp_obj,
        "temp_amb_c": temp_amb,
        "vib_rms_g": vib_rms,
        "vib_peak_g": vib_peak,
        "vib_crest": vib_crest,
        "vib_peak_freq_hz": vib_peak_freq,
        "vib_e_0_50": e0_50,
        "vib_e_50_150": e50_150,
        "vib_e_150_200": e150_200,
        "curr_rms_a": curr_rms,
        "temp_slope_c_per_min": slope,
        "status_temp": s_temp,
        "status_vib": s_vib,
        "status_curr": s_cur,
        "status_overall": overall
    })

    # 6) Event logging + email alerts
    if overall != "OK":
        msg = f"{overall}: T={temp_obj}, V_rms={vib_rms}, I_rms={curr_rms}, peakF={vib_peak_freq}, slope={slope}"
        maybe_log_event(device_id, overall, msg)

    # 7) Push to live stream clients
    payload = json.dumps(latest)
    dead = []
    for q in list(clients):
        try:
            q.append(payload)
        except Exception:
            dead.append(q)
    for d in dead:
        if d in clients:
          clients.remove(d)

    return JSONResponse({"ok": True})

@app.get("/history")
def history(device_id: str = "CRANE_NODE_01", limit: int = 300):
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("""SELECT ts, temp_obj, vib_rms, curr_rms, vib_peak_freq, status_overall
                   FROM samples WHERE device_id=?
                   ORDER BY ts DESC LIMIT ?""", (device_id, limit))
    rows = cur.fetchall()
    con.close()
    rows.reverse()
    out = []
    for r in rows:
        out.append({
            "ts": r[0],
            "temp_obj": r[1],
            "vib_rms": r[2],
            "curr_rms": r[3],
            "vib_peak_freq": r[4],
            "status_overall": r[5]
        })
    return out

@app.get("/stream")
def stream():
    q = deque()
    clients.append(q)

    def event_gen():
        yield f"data: {json.dumps(latest)}\n\n"
        while True:
            if q:
                msg = q.popleft()
                yield f"data: {msg}\n\n"
            time.sleep(0.1)

    return StreamingResponse(event_gen(), media_type="text/event-stream")

@app.get("/events")
def get_events():
    return list(events)

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Crane Monitor Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: Arial; margin: 12px; background:#0b1220; color:#e6e8ef; }
    .grid { display:grid; grid-template-columns: 1fr; gap: 10px; max-width: 980px; margin:auto; }
    .card { border:1px solid #1c2a44; border-radius:14px; padding:12px; background:#0f1a30; }
    .row { display:flex; justify-content:space-between; margin:6px 0; }
    .ok { color:#2ee59d; font-weight:bold; }
    .warn { color:#ffcc66; font-weight:bold; }
    .fault { color:#ff5c6a; font-weight:bold; }
    .small { color:#9aa6c0; font-size:12px; }
    button { padding:10px 12px; border-radius:10px; border:1px solid #243a64; background:#122245; color:#e6e8ef; }
    canvas { background:#0f1a30; border-radius:12px; }
  </style>
</head>
<body>
<div class="grid">
  <div class="card">
    <h2>Remote Crane Condition Monitor</h2>
    <div class="row"><div>Device</div><div id="dev">-</div></div>
    <div class="row"><div>Overall</div><div id="overall" class="ok">OK</div></div>
    <div class="row"><div>Temp (obj)</div><div id="temp">-</div></div>
    <div class="row"><div>Temp slope</div><div id="slope">-</div></div>
    <div class="row"><div>Vib RMS</div><div id="vib">-</div></div>
    <div class="row"><div>FFT Peak Freq</div><div id="pf">-</div></div>
    <div class="row"><div>Current RMS</div><div id="cur">-</div></div>
    <div class="small" id="ts">-</div>
  </div>

  <div class="card">
    <h3>Trends (last samples)</h3>
    <canvas id="chart" height="140"></canvas>
  </div>

  <div class="card">
    <h3>Event Log</h3>
    <div id="elog">No events</div>
    <button onclick="loadEvents()">Refresh Events</button>
  </div>
</div>

<script>
function clsFor(s){
  s = (s||"OK").toUpperCase();
  if(s==="FAULT") return "fault";
  if(s==="WARN") return "warn";
  return "ok";
}

const ctx = document.getElementById("chart");
const chart = new Chart(ctx, {
  type: "line",
  data: { labels: [], datasets: [
    { label: "Temp (°C)", data: [] },
    { label: "Vib RMS (g)", data: [] },
    { label: "Current (A)", data: [] },
    { label: "Peak Freq (Hz)", data: [] },
  ]},
  options: {
    responsive: true,
    animation: false,
    plugins: { legend: { labels: { color:"#e6e8ef" } } },
    scales: {
      x: { ticks: { color:"#9aa6c0" } },
      y: { ticks: { color:"#9aa6c0" } }
    }
  }
});

async function loadHistory(){
  const r = await fetch("/history?device_id=CRANE_NODE_01&limit=120");
  const h = await r.json();
  chart.data.labels = h.map(x => new Date(x.ts*1000).toLocaleTimeString());
  chart.data.datasets[0].data = h.map(x => x.temp_obj);
  chart.data.datasets[1].data = h.map(x => x.vib_rms);
  chart.data.datasets[2].data = h.map(x => x.curr_rms);
  chart.data.datasets[3].data = h.map(x => x.vib_peak_freq);
  chart.update();
}

const es = new EventSource("/stream");
es.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  document.getElementById("dev").innerText = d.device_id || "-";

  const o = document.getElementById("overall");
  o.innerText = d.status_overall || "OK";
  o.className = clsFor(d.status_overall);

  document.getElementById("temp").innerText =
    (d.temp_obj_c!=null ? d.temp_obj_c.toFixed(2)+" °C" : "null") + " ("+(d.status_temp||"")+")";
  document.getElementById("vib").innerText =
    (d.vib_rms_g!=null ? d.vib_rms_g.toFixed(4)+" g" : "null") + " ("+(d.status_vib||"")+")";
  document.getElementById("cur").innerText =
    (d.curr_rms_a!=null ? d.curr_rms_a.toFixed(2)+" A" : "null") + " ("+(d.status_curr||"")+")";

  document.getElementById("pf").innerText =
    (d.vib_peak_freq_hz!=null ? d.vib_peak_freq_hz.toFixed(1)+" Hz" : "null");

  document.getElementById("slope").innerText =
    (d.temp_slope_c_per_min!=null ? d.temp_slope_c_per_min.toFixed(2)+" °C/min" : "-");

  const t = d.ts ? new Date(d.ts*1000).toLocaleTimeString() : "-";
  document.getElementById("ts").innerText = "Last update: " + t;

  // refresh history occasionally
  if(Math.random() < 0.2) loadHistory();
};

async function loadEvents(){
  const r = await fetch("/events");
  const e = await r.json();
  const box = document.getElementById("elog");
  if(!e.length){ box.innerText = "No events"; return; }
  box.innerHTML = e.slice(0,12).map(x =>
    `<div><b class="${clsFor(x.severity)}">${x.severity}</b> ${new Date(x.ts*1000).toLocaleTimeString()} - ${x.message}</div>`
  ).join("");
}
loadEvents();
loadHistory();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
