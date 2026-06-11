"""
app/app.py
──────────
Flask web application for Driver Alert System.

Routes
------
GET  /            – Web dashboard
GET  /video_feed  – MJPEG stream (annotated frames)
GET  /stats       – JSON: current metrics + alert state
GET  /alert_log   – JSON: recent alert events
POST /settings    – Update thresholds + audio toggle
POST /reset       – Reset alert counters
GET  /health      – Health check
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import threading, time
import cv2
from flask import Flask, Response, jsonify, render_template, request

from utils.detector      import DrowsinessDetector
from utils.alert_manager import AlertManager

app      = Flask(__name__)
detector = DrowsinessDetector()
alerter  = AlertManager(audio_enabled=True)
_lock    = threading.Lock()
_latest  = {}
_running = False
_cap     = None


def _gen_frames():
    global _running, _cap, _latest
    _cap = cv2.VideoCapture(0)
    _cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    _cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    _cap.set(cv2.CAP_PROP_FPS, 30)
    _running = True

    while _running:
        ok, frame = _cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        result = detector.process_frame(frame)
        alerter.update(result.alert_level, result.alert_reason)

        with _lock:
            _latest = {
                'ear':               result.ear,
                'mar':               result.mar,
                'left_ear':          result.left_ear,
                'right_ear':         result.right_ear,
                'pitch':             result.pitch,
                'yaw':               result.yaw,
                'roll':              result.roll,
                'eye_closed_frames': result.eye_closed_frames,
                'yawn_frames':       result.yawn_frames,
                'alert_level':       result.alert_level,
                'alert_reason':      result.alert_reason,
                'face_detected':     result.face_detected,
                'fps':               round(result.fps, 1),
                'flash':             alerter.flash_active,
            }

        if result.annotated_frame is not None:
            _, buf = cv2.imencode('.jpg', result.annotated_frame,
                                  [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + buf.tobytes() + b'\r\n')

    if _cap:
        _cap.release()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(_gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    with _lock:
        data = dict(_latest)
    data['ear_threshold'] = detector.ear_threshold
    data['mar_threshold'] = detector.mar_threshold
    data['warn_frames']   = detector.warn_frames
    data['danger_frames'] = detector.danger_frames
    return jsonify(data)

@app.route('/alert_log')
def alert_log():
    return jsonify({'log': alerter.get_log(50)})

@app.route('/settings', methods=['POST'])
def settings():
    data = request.get_json(silent=True) or {}
    if 'ear_threshold' in data:
        detector.ear_threshold = float(data['ear_threshold'])
    if 'mar_threshold' in data:
        detector.mar_threshold = float(data['mar_threshold'])
    if 'audio_enabled' in data:
        alerter.audio_enabled = bool(data['audio_enabled'])
    return jsonify({'ok': True,
                    'ear_threshold': detector.ear_threshold,
                    'mar_threshold': detector.mar_threshold})

@app.route('/reset', methods=['POST'])
def reset():
    detector.reset()
    alerter.reset()
    return jsonify({'ok': True})

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'running': _running})

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
