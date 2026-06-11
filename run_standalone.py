"""
run_standalone.py
─────────────────
Run the Driver Alert System directly from webcam — no browser needed.
Opens an OpenCV window with real-time annotated feed.

Usage:
    python run_standalone.py
    python run_standalone.py --cam 0 --ear 0.22 --no-audio
"""

import argparse, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import cv2
from utils.detector      import DrowsinessDetector
from utils.alert_manager import AlertManager

ALERT_COLORS = {0: (50, 205, 50), 1: (0, 165, 255), 2: (0, 0, 220)}


def main(args):
    detector = DrowsinessDetector(
        ear_threshold=args.ear,
        mar_threshold=args.mar,
    )
    alerter = AlertManager(audio_enabled=not args.no_audio)

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f'[ERROR] Cannot open camera {args.cam}')
        sys.exit(1)

    print(f'[INFO] Camera {args.cam} opened')
    print('[INFO] Press Q to quit | R to reset counters | A to toggle audio')

    while True:
        ok, frame = cap.read()
        if not ok:
            print('[WARN] Frame grab failed')
            continue

        result  = detector.process_frame(frame)
        triggered = alerter.update(result.alert_level, result.alert_reason)

        if triggered['audio']:
            level_str = ['', 'WARNING', '⚠ DROWSINESS DETECTED'][result.alert_level]
            print(f'[{time.strftime("%H:%M:%S")}] {level_str}  '
                  f'EAR={result.ear:.3f}  '
                  f'Pitch={result.pitch:+.1f}°  '
                  f'Reason: {result.alert_reason}')

        display = result.annotated_frame if result.annotated_frame is not None else frame

        # Flash border on DANGER
        if result.alert_level == 2 and alerter.flash_active:
            h, w = display.shape[:2]
            cv2.rectangle(display, (0, 0), (w-1, h-1), (0, 0, 255), 8)

        cv2.imshow('Driver Alert System  [Q=quit  R=reset  A=audio]', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            detector.reset()
            alerter.reset()
            print('[INFO] Counters reset')
        elif key == ord('a'):
            alerter.audio_enabled = not alerter.audio_enabled
            print(f'[INFO] Audio {"enabled" if alerter.audio_enabled else "disabled"}')

    cap.release()
    cv2.destroyAllWindows()

    if alerter.alert_log:
        print('\n── Alert log ──────────────────────────')
        for entry in alerter.get_log():
            print(f'  {entry["time"]}  {entry["level"]:<8}  {entry["reason"]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Driver Alert System – Standalone')
    p.add_argument('--cam',      type=int,   default=0,    help='Camera index')
    p.add_argument('--ear',      type=float, default=0.22, help='EAR threshold')
    p.add_argument('--mar',      type=float, default=0.60, help='MAR threshold (yawn)')
    p.add_argument('--no-audio', action='store_true',      help='Disable audio alerts')
    main(p.parse_args())
