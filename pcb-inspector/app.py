import os, json, time, threading, subprocess, webbrowser
from datetime import datetime
import cv2, numpy as np
from flask import Flask, Response, jsonify, request, render_template, send_from_directory
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "best.pt")
CAP_DIR = os.path.join(BASE, "captures")
HIST = os.path.join(BASE, "history.json")
os.makedirs(CAP_DIR, exist_ok=True)

app = Flask(__name__)
infer_lock = threading.Lock()
S = {"model": None, "conf": 0.25, "imgsz": 640, "cam_on": False, "cam_idx": 0,
     "jpg": None, "seq": 0, "dets": [], "last": None, "fps": 0.0, "error": ""}
try:
    history = json.load(open(HIST, encoding="utf-8"))
except Exception:
    history = []


def load_model():
    with infer_lock:
        S["model"] = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def infer(img):
    r = S["model"].predict(img, conf=S["conf"], imgsz=S["imgsz"], verbose=False)[0]
    dets = [{"cls": r.names[int(c)], "conf": round(float(p), 3)}
            for c, p in zip(r.boxes.cls, r.boxes.conf)]
    return r.plot(), dets


def open_cam(idx):
    backs = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for b in backs:
        cap = cv2.VideoCapture(idx, b)
        if not cap.isOpened():
            cap.release(); continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        t = time.time()
        while time.time() - t < 4:
            ok, f = cap.read()
            if ok and f.mean() > 3:
                return cap
        cap.release()
    return None


def cam_loop():
    cap, idx, t0, fails = None, None, time.time(), 0
    while True:
        if not S["cam_on"]:
            if cap:
                cap.release(); cap = None
            S["jpg"], S["dets"] = None, []
            time.sleep(0.1); continue
        if cap is None or idx != S["cam_idx"]:
            if cap:
                cap.release()
            idx = S["cam_idx"]
            cap = open_cam(idx)
            if cap is None:
                S["cam_on"], S["error"] = False, f"Caméra {idx} : aucune image utilisable (essayez une autre caméra, vérifiez l'obturateur ou la lumière)"
                continue
            S["error"] = ""
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 60:
                S["cam_on"], S["error"] = False, "Lecture impossible : la caméra est peut-être utilisée par une autre application"
                fails = 0
            time.sleep(0.05); continue
        fails = 0
        if S["model"] is not None:
            with infer_lock:
                out, dets = infer(frame)
        else:
            out, dets = frame, [] 
        S["dets"], S["last"] = dets, out
        S["jpg"] = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        S["seq"] += 1
        now = time.time(); S["fps"] = round(1 / max(now - t0, 1e-3), 1); t0 = now


def record(source, img, dets):
    now = datetime.now()
    name = now.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
    cv2.imwrite(os.path.join(CAP_DIR, name), img)
    e = {"time": now.strftime("%Y-%m-%d %H:%M:%S"), "source": source,
         "status": "NOK" if dets else "OK", "defects": dets, "image": name}
    history.insert(0, e); del history[500:]
    json.dump(history, open(HIST, "w", encoding="utf-8"))
    return e


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def gen():
        seq = -1
        while S["cam_on"]:
            j = S["jpg"]
            if j and S["seq"] != seq:
                seq = S["seq"]
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            else:
                time.sleep(0.02)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/captures/<path:f>")
def captures(f):
    return send_from_directory(CAP_DIR, f)


@app.route("/api/status")
def status():
    m, d = S["model"], S["dets"]
    st = "nomodel" if m is None else ("idle" if not S["cam_on"] else ("NOK" if d else "OK"))
    return jsonify(cam_on=S["cam_on"], model=m is not None, conf=S["conf"], status=st, dets=d,
                   fps=S["fps"], error=S["error"], classes=list(m.names.values()) if m else [])


@app.route("/api/camera", methods=["POST"])
def camera():
    j = request.get_json() or {}
    S["cam_idx"], S["error"] = int(j.get("index", 0)), ""
    S["cam_on"] = bool(j.get("on"))
    return jsonify(ok=True)


@app.route("/api/conf", methods=["POST"])
def conf():
    S["conf"] = min(0.95, max(0.05, float((request.get_json() or {}).get("conf", 0.25))))
    return jsonify(ok=True)


@app.route("/api/predict", methods=["POST"])
def predict():
    if S["model"] is None:
        return jsonify(error="Aucun modèle : place best.pt dans le dossier models/"), 400
    f = request.files.get("file")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR) if f else None
    if img is None:
        return jsonify(error="Image illisible"), 400
    with infer_lock:
        out, dets = infer(img)
    return jsonify(record("Image", out, dets))


@app.route("/api/capture", methods=["POST"])
def capture():
    if S["model"] is None:
        return jsonify(error="Aucun modèle : place best.pt dans models/"), 400
    if not S["cam_on"] or S["last"] is None:
        return jsonify(error="La caméra n'est pas active"), 400
    return jsonify(record("Caméra", S["last"].copy(), list(S["dets"])))


@app.route("/api/stats")
def stats():
    by = {}
    for h in history:
        for d in h["defects"]:
            by[d["cls"]] = by.get(d["cls"], 0) + 1
    nok = sum(h["status"] == "NOK" for h in history)
    t = len(history)
    return jsonify(total=t, ok=t - nok, nok=nok, rate=round(100 * nok / t, 1) if t else 0,
                   by_class=by, history=history[:30])


@app.route("/api/model", methods=["POST"])
def upload_model():
    f = request.files.get("file")
    if not f or not f.filename.endswith(".pt"):
        return jsonify(error="Fichier .pt requis"), 400
    tmp = os.path.join(BASE, "models", "upload.pt")
    f.save(tmp)
    try:
        YOLO(tmp)
    except Exception as e:
        os.remove(tmp)
        return jsonify(error=f"Modèle invalide : {e}"), 400
    os.replace(tmp, MODEL_PATH)
    load_model()
    return jsonify(ok=True)


@app.route("/api/reset", methods=["POST"])
def reset():
    history.clear()
    json.dump(history, open(HIST, "w", encoding="utf-8"))
    return jsonify(ok=True)


def open_edge(url):
    try:
        subprocess.Popen(["cmd", "/c", "start", "msedge", url])
    except Exception:
        webbrowser.open(url)


if __name__ == "__main__":
    load_model()
    threading.Thread(target=cam_loop, daemon=True).start()
    URL = "http://127.0.0.1:5000"
    print("Dashboard :", URL)
    threading.Timer(1.5, open_edge, args=[URL]).start()
    app.run(host="127.0.0.1", port=5000, threaded=True)