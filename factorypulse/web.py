"""Zero-configuration local web console.

Run ``python -m factorypulse.web`` and open the printed URL.  The HTML uses
relative fetch URLs, so it also works behind Arena's preview proxy without
calling localhost from the browser.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .alerts import HysteresisAlertEngine, process_prediction
from .copilot import Copilot
from .demo import load_or_train_model, seed_demo
from .domain import utc_now
from .features import feature_snapshot
from .models import EnsembleModel
from .runtime import get_model
from .storage import SQLiteStorage
from .validation import validate_batch

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FactoryPulse · Equipment intelligence</title>
<style>
:root{--bg:#0c1220;--panel:#131e31;--panel2:#192840;--text:#e7eef9;--muted:#91a4bd;--cyan:#4fd1c5;--amber:#f6ad55;--red:#fc8181;--line:#26364e}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(135deg,#0c1220,#111c2d);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:22px 34px;border-bottom:1px solid var(--line);background:#0c1220cc;position:sticky;top:0;z-index:2}
.brand{display:flex;align-items:center;gap:12px}.logo{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,var(--cyan),#3182ce);display:grid;place-items:center;color:#07131b;font-weight:900;font-size:20px}h1{font-size:20px;margin:0;letter-spacing:-.4px}.subtitle{color:var(--muted);font-size:12px}.status{color:var(--cyan);font-size:12px;border:1px solid #2c6b6b;padding:6px 10px;border-radius:20px}
main{max-width:1500px;margin:auto;padding:26px 34px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}.card{background:linear-gradient(145deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:14px;padding:17px;box-shadow:0 8px 25px #0002}.metric{font-size:28px;font-weight:750;margin:5px 0}.label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:1px}.good{color:var(--cyan)}.warn{color:var(--amber)}.bad{color:var(--red)}
.section-title{display:flex;justify-content:space-between;align-items:center;margin:28px 0 12px}h2{font-size:17px;margin:0}button{cursor:pointer;border:0;border-radius:8px;background:var(--cyan);color:#07131b;font-weight:700;padding:9px 13px}button.secondary{background:var(--panel2);color:var(--text);border:1px solid var(--line)}button:hover{filter:brightness(1.1)}
.fleet{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}.machine{cursor:pointer;transition:.15s}.machine:hover{transform:translateY(-2px);border-color:var(--cyan)}.machine-top{display:flex;justify-content:space-between;gap:8px}.machine-id{font-weight:750;font-size:16px}.machine-meta{color:var(--muted);font-size:12px;margin-top:4px}.healthbar{height:6px;background:#0b1320;border-radius:5px;margin-top:14px;overflow:hidden}.healthbar span{display:block;height:100%;background:var(--cyan)}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:11px 10px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.7px}td{font-size:13px}.pill{display:inline-block;padding:3px 8px;border-radius:20px;background:#263a51;color:var(--text);font-size:11px}.pill.critical{background:#673b3b;color:#ffd4d4}.pill.warning{background:#65502d;color:#ffe1a8}.pill.info{background:#214d51;color:#b9f5ee}
.columns{display:grid;grid-template-columns:1.25fr .75fr;gap:18px}.chat{display:flex;flex-direction:column;gap:10px}.messages{height:220px;overflow:auto;background:#0c1524;border:1px solid var(--line);border-radius:10px;padding:12px}.message{margin:8px 0;padding:10px;border-radius:9px;background:var(--panel2);white-space:pre-wrap}.message.user{background:#183c46;margin-left:35px}.message.assistant{margin-right:35px}.row{display:flex;gap:8px}.row input,.row textarea{flex:1;background:#0c1524;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px;outline:none}.row input:focus,.row textarea:focus{border-color:var(--cyan)}.citations{color:var(--muted);font-size:11px;margin-top:8px}.empty{color:var(--muted);padding:20px;text-align:center}.toast{position:fixed;bottom:20px;right:20px;background:var(--panel2);border:1px solid var(--cyan);padding:12px 16px;border-radius:9px;display:none}
@media(max-width:850px){.columns{grid-template-columns:1fr}main{padding:18px}header{padding:16px 18px}.hide-small{display:none}}
</style>
</head>
<body>
<header><div class="brand"><div class="logo">F</div><div><h1>FactoryPulse</h1><div class="subtitle">Industrial equipment intelligence · combined M1–M6 demo</div></div></div><div class="status" id="status">● connecting</div></header>
<main>
<div class="grid" id="metrics"><div class="card"><div class="label">Fleet</div><div class="metric" id="machines">–</div><div class="label">registered assets</div></div><div class="card"><div class="label">Telemetry</div><div class="metric" id="telemetry">–</div><div class="label">stored readings</div></div><div class="card"><div class="label">Open alerts</div><div class="metric warn" id="alerts">–</div><div class="label">require review</div></div><div class="card"><div class="label">Work orders</div><div class="metric good" id="orders">–</div><div class="label">grounded drafts</div></div></div>
<div class="section-title"><h2>Fleet health</h2><button class="secondary" onclick="loadAll()">Refresh</button></div>
<div class="fleet" id="fleet"><div class="empty">Loading machines…</div></div>
<div class="columns" style="margin-top:26px"><div><div class="section-title"><h2>Alert queue</h2><span class="label">hysteresis protected</span></div><div class="card" style="padding:0;overflow:auto"><table><thead><tr><th>Asset</th><th>Type</th><th>Severity</th><th>Message</th><th></th></tr></thead><tbody id="alertRows"></tbody></table></div></div>
<div><div class="section-title"><h2>Maintenance copilot</h2><span class="label">citation grounded</span></div><div class="card chat"><div class="messages" id="messages"><div class="message assistant">Ask about a machine’s health, RUL, anomaly, or request a draft work order.</div></div><div class="row"><input id="machine" placeholder="Machine ID (optional)"><button onclick="askCopilot()">Ask</button></div><div class="row"><textarea id="question" rows="2" placeholder="e.g. Why is BRG-04 vibrating?"></textarea></div><button class="secondary" onclick="draftOrder()">Draft work order</button></div></div></div>
</main><div class="toast" id="toast"></div>
<script>
const $=id=>document.getElementById(id);let currentMachine='';
async function api(path,options={}){const r=await fetch(path,{headers:{'Content-Type':'application/json'},...options});if(!r.ok)throw new Error(await r.text());return r.json()}
function toast(text){$('toast').textContent=text;$('toast').style.display='block';setTimeout(()=>$('toast').style.display='none',2500)}
async function loadAll(){try{const [stats,machines,alerts,orders]=await Promise.all([api('/api/stats'),api('/api/machines'),api('/api/alerts'),api('/api/work-orders')]);$('status').textContent='● online';$('status').style.color='var(--cyan)';$('machines').textContent=stats.machines;$('telemetry').textContent=stats.telemetry.toLocaleString();$('alerts').textContent=stats.open_alerts;$('orders').textContent=stats.work_orders;renderFleet(machines);renderAlerts(alerts)}catch(e){$('status').textContent='● offline';$('status').style.color='var(--red)';toast(e.message)}}
function renderFleet(machines){if(!machines.length){$('fleet').innerHTML='<div class="empty">No assets yet</div>';return}$('fleet').innerHTML=machines.map(m=>{const p=m.latest_prediction||{};const health=p.health_score??'–';const color=health>=70?'var(--cyan)':health>=40?'var(--amber)':'var(--red)';return `<div class="card machine" onclick="selectMachine('${m.machine_id}')"><div class="machine-top"><div><div class="machine-id">${m.machine_id}</div><div class="machine-meta">${m.asset_type} · ${m.location}</div></div><span class="pill ${m.open_alerts?'warning':''}">${m.open_alerts} alert${m.open_alerts===1?'':'s'}</span></div><div class="metric" style="color:${color}">${typeof health==='number'?health.toFixed(1):health}<span style="font-size:12px;color:var(--muted)"> /100</span></div><div class="label">health score</div><div class="healthbar"><span style="width:${health=== '–'?0:health}%;background:${color}"></span></div><div class="machine-meta" style="margin-top:10px">${p.rul_hours!=null?'RUL '+p.rul_hours.toFixed(1)+' h':' awaiting prediction'}</div></div>`}).join('')}
function renderAlerts(alerts){$('alertRows').innerHTML=alerts.length?alerts.map(a=>`<tr><td>${a.machine_id}</td><td>${a.alert_type}</td><td><span class="pill ${a.severity}">${a.severity}</span></td><td>${a.message}</td><td><button class="secondary" onclick="ack(${a.id})">Ack</button></td></tr>`).join(''):'<tr><td colspan="5" class="empty">No alerts — fleet is quiet</td></tr>'}
async function selectMachine(id){currentMachine=id;$('machine').value=id;const d=await api('/api/machines/'+id);toast(`${id}: ${d.latest_readings.length} latest sensor readings`)}
async function ack(id){await api('/api/alerts/'+id+'/acknowledge',{method:'POST',body:'{}'});loadAll()}
function addMessage(text,kind='assistant'){const e=document.createElement('div');e.className='message '+kind;e.textContent=text;$('messages').appendChild(e);$('messages').scrollTop=$('messages').scrollHeight}
async function askCopilot(order=false){const q=$('question').value.trim()||'What is the current maintenance status?';const mid=$('machine').value.trim()||null;addMessage(q,'user');try{const r=await api('/api/copilot',{method:'POST',body:JSON.stringify({message:q,machine_id:mid,create_work_order:order})});addMessage(r.response);if(r.citations?.length)addMessage('Sources: '+r.citations.map(c=>c.title).join(' · '));if(order)loadAll()}catch(e){addMessage(e.message)}finally{$('question').value=''}}
function askCopilot(){askCopilot(false)}function draftOrder(){askCopilot(true)}
loadAll();setInterval(loadAll,15000);
</script></body></html>"""


class Dashboard:
    def __init__(self, storage: SQLiteStorage, model: EnsembleModel | None = None) -> None:
        self.storage = storage
        self.model = model
        self.alert_engine = HysteresisAlertEngine()
        self.copilot = Copilot.from_env(storage)

    def current_model(self) -> EnsembleModel:
        if self.model is None:
            self.model = get_model(self.storage)
        return self.model

    def machines(self) -> list[dict[str, Any]]:
        result = []
        for machine in self.storage.list_machines():
            item = machine.to_dict()
            predictions = self.storage.list_predictions(machine.machine_id, limit=1)
            item["latest_prediction"] = predictions[0].to_dict() if predictions else None
            item["open_alerts"] = len(self.storage.list_active_alerts(machine.machine_id))
            result.append(item)
        return result

    def ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw = payload.get("readings", [payload] if "machine_id" in payload else [])
        valid, issues = validate_batch(raw)
        result = self.storage.insert_telemetry(valid)
        for issue in issues:
            self.storage.dead_letter(
                raw[issue.index] if issue.index < len(raw) else {}, "validation", issue.reason
            )
        predictions = []
        for machine_id in {r.machine_id for r in valid}:
            history = self.storage.telemetry_history(machine_id, limit=1000)
            snapshot = feature_snapshot(history, machine_id=machine_id)
            self.storage.save_features(utc_now(), machine_id, snapshot)
            prediction = self.current_model().predict(machine_id, history)
            predictions.append(process_prediction(self.storage, prediction, self.alert_engine))
        return {
            "accepted": result["accepted"],
            "duplicates": result["duplicates"],
            "rejected": len(issues),
            "errors": [i.to_dict() for i in issues],
            "predictions": predictions,
        }


class Handler(BaseHTTPRequestHandler):
    dashboard: Dashboard

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep preview logs concise.
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(status, json.dumps(value, default=str).encode(), "application/json; charset=utf-8")

    def do_OPTIONS(self) -> None:  # preview / browser convenience
        self._send(204, b"", "text/plain")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in {"/", "/index.html"}:
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
            return
        try:
            if path == "/api/health":
                self._json(self.storage.health())
            elif path == "/api/stats":
                self._json(self.storage.stats())
            elif path == "/api/machines":
                self._json(self.dashboard.machines())
            elif path.startswith("/api/machines/"):
                machine_id = path.rsplit("/", 1)[-1]
                machine = self.storage.get_machine(machine_id)
                if not machine:
                    self._json({"error": "not found"}, 404)
                else:
                    self._json(
                        {
                            "machine": machine.to_dict(),
                            "sensors": self.storage.list_sensors(machine_id),
                            "latest_readings": [
                                r.to_dict() for r in self.storage.latest_readings(machine_id)
                            ],
                            "predictions": [
                                p.to_dict() for p in self.storage.list_predictions(machine_id, 20)
                            ],
                        }
                    )
            elif path == "/api/alerts":
                query = parse_qs(parsed.query)
                machine_id = query.get("machine_id", [None])[0]
                status = query.get("status", [None])[0]
                self._json([a.to_dict() for a in self.storage.list_alerts(machine_id, status=status)])
            elif path == "/api/work-orders":
                self._json([o.to_dict() for o in self.storage.list_work_orders()])
            elif path == "/api/drift":
                self._json(self.storage.list_drift())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:
            self._json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/telemetry":
                self._json(self.dashboard.ingest(payload))
            elif path == "/api/predict":
                machine_id = payload.get("machine_id")
                readings = self.storage.telemetry_history(machine_id, limit=1000) if machine_id else []
                if not readings:
                    self._json({"error": "machine_id with telemetry is required"}, 422)
                else:
                    prediction = self.dashboard.current_model().predict(machine_id, readings)
                    self._json(process_prediction(self.storage, prediction, self.dashboard.alert_engine))
            elif path == "/api/copilot":
                result = self.dashboard.copilot.answer(
                    payload.get("message", payload.get("query", "")),
                    payload.get("machine_id"),
                    bool(payload.get("create_work_order")),
                )
                self._json(result)
            elif path.startswith("/api/alerts/") and path.endswith("/acknowledge"):
                alert_id = int(path.split("/")[-2])
                self._json(
                    self.storage.acknowledge_alert(alert_id, payload.get("user", "operator")).to_dict()
                )
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:
            self._json({"error": str(exc)}, 400)


def make_server(
    host: str = "0.0.0.0", port: int = 8000, storage: SQLiteStorage | None = None, demo: bool = True
) -> ThreadingHTTPServer:
    storage = storage or SQLiteStorage(os.environ.get("SQLITE_PATH", "factorypulse.db"))
    model = None
    if demo:
        if not storage.list_machines():
            seed_demo(storage, periods=32)
        model = load_or_train_model(storage)
    dashboard = Dashboard(storage, model)
    if demo and model is not None:
        # Populate the initial fleet view without requiring a separate training
        # or prediction command before the console becomes useful.
        for machine in storage.list_machines():
            if storage.list_predictions(machine.machine_id, limit=1):
                continue
            readings = storage.latest_readings(machine.machine_id)
            if readings:
                prediction = model.predict(machine.machine_id, readings)
                process_prediction(storage, prediction, dashboard.alert_engine)
    handler = type("FactoryPulseHandler", (Handler,), {"dashboard": dashboard, "storage": storage})
    server = ThreadingHTTPServer((host, port), handler)
    server.dashboard = dashboard  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FactoryPulse local web console")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--no-demo", action="store_true")
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port, demo=not args.no_demo)
    print(f"FactoryPulse console listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
