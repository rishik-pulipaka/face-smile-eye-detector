import cv2
import math
import time
import os
import csv
from datetime import datetime
import mediapipe as mp

CALIBRATION_SECONDS = 5.0
ALPHA_UP, ALPHA_DOWN = 0.55, 0.25
TH_ON_DEFAULT, TH_OFF_DEFAULT = 1.70, 1.45
FRAME_SCALE = 1.0
MAX_FACES = 1
LOG_EVERY_N_FRAMES = 2

mp_face = mp.solutions.face_mesh
TESSELATION = mp_face.FACEMESH_TESSELATION

os.makedirs("samples", exist_ok=True)
os.makedirs("logs", exist_ok=True)
log_path = os.path.join("logs", "mediapipe_smiles.csv")
if not os.path.exists(log_path):
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["timestamp","label","score","th_on","th_off","L_eye","L_EAR","L_on","L_off","R_eye","R_EAR","R_on","R_off","saved_snapshot"])

cap = cv2.VideoCapture(2)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check permissions and index.")

def put(img, text, x, y, s=0.6, col=(0,255,0), th=2):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)

def d(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def pt(lm, i, W, H):
    return (lm[i].x * W, lm[i].y * H)

def rect_from_points(points, pad=0, W=None, H=None):
    xs = [p[0] for p in points]; ys = [p[1] for p in points]
    x1, y1, x2, y2 = min(xs)-pad, min(ys)-pad, max(xs)+pad, max(ys)+pad
    if W is not None and H is not None:
        x1 = max(0, min(int(x1), W-1)); y1 = max(0, min(int(y1), H-1))
        x2 = max(0, min(int(x2), W-1)); y2 = max(0, min(int(y2), H-1))
    return (int(x1), int(y1), int(x2), int(y2))

L_CORNER, R_CORNER = 61, 291
UPPER_INNER, LOWER_INNER = 13, 14
L_CHEEK, R_CHEEK = 234, 454
FOREHEAD, CHIN = 10, 152

RE_C1, RE_C2 = 33, 133
RE_U1, RE_U2, RE_L1, RE_L2 = 159, 160, 145, 144
LE_C1, LE_C2 = 362, 263
LE_U1, LE_U2, LE_L1, LE_L2 = 386, 385, 374, 380

ema_smile = 0.0
ema_L = 0.0
ema_R = 0.0
th_on_smile, th_off_smile = TH_ON_DEFAULT, TH_OFF_DEFAULT
L_on_close, L_off_close = 0.22, 0.26
R_on_close, R_off_close = 0.22, 0.26
calibrating = True
calib_vals_smile = []
calib_vals_LE = []
calib_vals_RE = []
t0 = time.time()
prev_label = "Neutral"
prev_L = "Open"
prev_R = "Open"
fps = 0.0; prev_time = time.time(); frames = 0
frame_idx = 0

print("Press 's' to save snapshot, 'q' to quit.")

with mp_face.FaceMesh(max_num_faces=MAX_FACES, refine_landmarks=True, min_detection_confidence=0.6, min_tracking_confidence=0.6) as mesh:
    while True:
        ok, frame = cap.read()
        if not ok: break
        if FRAME_SCALE != 1.0:
            frame = cv2.resize(frame, (0,0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)

        frames += 1
        now = time.time()
        if now - prev_time >= 1.0:
            fps = frames / (now - prev_time)
            prev_time = now
            frames = 0

        label = prev_label
        score = None
        LEAR = None
        REAR = None
        L_state = prev_L
        R_state = prev_R

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            lc = pt(lm, L_CORNER, W, H); rc = pt(lm, R_CORNER, W, H)
            up = pt(lm, UPPER_INNER, W, H); lo = pt(lm, LOWER_INNER, W, H)
            lcheek = pt(lm, L_CHEEK, W, H); rcheek = pt(lm, R_CHEEK, W, H)
            forehead = pt(lm, FOREHEAD, W, H); chin = pt(lm, CHIN, W, H)
            face_w = d(lcheek, rcheek)
            mouth_w = d(lc, rc)
            mouth_h = d(up, lo)
            if mouth_h > 1e-6 and face_w > 1e-6:
                raw = (mouth_w / mouth_h) * (mouth_w / face_w) * 2.0
                score = raw
                if calibrating:
                    calib_vals_smile.append(raw)
                else:
                    if raw >= th_on_smile:
                        ema_smile = (1 - ALPHA_UP) * ema_smile + ALPHA_UP * 1.0
                    elif raw <= th_off_smile:
                        ema_smile = (1 - ALPHA_DOWN) * ema_smile + ALPHA_DOWN * 0.0
                    if ema_smile > 0.6:
                        label = "Smiling"
                    elif ema_smile < 0.4:
                        label = "Neutral"
                    else:
                        label = prev_label

            LE_h = d(pt(lm, LE_C1, W, H), pt(lm, LE_C2, W, H))
            LE_v1 = d(pt(lm, LE_U1, W, H), pt(lm, LE_L1, W, H))
            LE_v2 = d(pt(lm, LE_U2, W, H), pt(lm, LE_L2, W, H))
            if LE_h > 1e-6:
                LEAR = (LE_v1 + LE_v2) / (2.0 * LE_h)
                if calibrating:
                    calib_vals_LE.append(LEAR)
                else:
                    if LEAR <= L_on_close:
                        ema_L = (1 - ALPHA_UP) * ema_L + ALPHA_UP * 1.0
                    elif LEAR >= L_off_close:
                        ema_L = (1 - ALPHA_DOWN) * ema_L + ALPHA_DOWN * 0.0
                    if ema_L > 0.6:
                        L_state = "Closed"
                    elif ema_L < 0.4:
                        L_state = "Open"
                    else:
                        L_state = prev_L

            RE_h = d(pt(lm, RE_C1, W, H), pt(lm, RE_C2, W, H))
            RE_v1 = d(pt(lm, RE_U1, W, H), pt(lm, RE_L1, W, H))
            RE_v2 = d(pt(lm, RE_U2, W, H), pt(lm, RE_L2, W, H))
            if RE_h > 1e-6:
                REAR = (RE_v1 + RE_v2) / (2.0 * RE_h)
                if calibrating:
                    calib_vals_RE.append(REAR)
                else:
                    if REAR <= R_on_close:
                        ema_R = (1 - ALPHA_UP) * ema_R + ALPHA_UP * 1.0
                    elif REAR >= R_off_close:
                        ema_R = (1 - ALPHA_DOWN) * ema_R + ALPHA_DOWN * 0.0
                    if ema_R > 0.6:
                        R_state = "Closed"
                    elif ema_R < 0.4:
                        R_state = "Open"
                    else:
                        R_state = prev_R

            overlay = frame.copy()
            teal = (200,200,0)
            for a,b in TESSELATION:
                pa = pt(lm, a, W, H); pb = pt(lm, b, W, H)
                cv2.line(overlay, (int(pa[0]),int(pa[1])), (int(pb[0]),int(pb[1])), teal, 1, cv2.LINE_AA)
            for i in range(468):
                p = pt(lm, i, W, H)
                cv2.circle(overlay, (int(p[0]),int(p[1])), 1, teal, -1, cv2.LINE_AA)
            lime = (50,205,50)
            cv2.circle(overlay, (int(lc[0]),int(lc[1])), 3, lime, -1, cv2.LINE_AA)
            cv2.circle(overlay, (int(rc[0]),int(rc[1])), 3, lime, -1, cv2.LINE_AA)
            frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

        if calibrating:
            elapsed = now - t0
            put(frame, f"Calibrating... keep neutral and eyes open ({max(0.0,CALIBRATION_SECONDS-elapsed):.1f}s)", 10, 100, s=0.6, col=(0,255,255))
            if elapsed >= CALIBRATION_SECONDS and len(calib_vals_smile) > 5 and len(calib_vals_LE) > 5 and len(calib_vals_RE) > 5:
                mu = sum(calib_vals_smile)/len(calib_vals_smile)
                th_on_smile = max(mu + 0.25, mu * 1.20)
                th_off_smile = (mu + th_on_smile) / 2.0
                muLE = sum(calib_vals_LE)/len(calib_vals_LE)
                muRE = sum(calib_vals_RE)/len(calib_vals_RE)
                L_off_close = max(0.20, muLE * 0.85)
                L_on_close = max(0.18, muLE * 0.72)
                R_off_close = max(0.20, muRE * 0.85)
                R_on_close = max(0.18, muRE * 0.72)
                ema_smile = 0.0; ema_L = 0.0; ema_R = 0.0
                calibrating = False

        put(frame, f"FPS: {fps:.1f}", 10, 25)
        if score is not None:
            put(frame, f"Smile Score: {score:.2f}", 10, 50)
        put(frame, f"Smile: {label}", 10, 75)
        if not calibrating:
            put(frame, f"Smile Th: {th_on_smile:.2f}/{th_off_smile:.2f}", 10, 100, s=0.55)
        if LEAR is not None:
            put(frame, f"L Eye: {L_state}  EAR:{LEAR:.3f}", 10, 130)
        if REAR is not None:
            put(frame, f"R Eye: {R_state}  EAR:{REAR:.3f}", 10, 155)
        if not calibrating:
            put(frame, f"L Th: {L_on_close:.3f}/{L_off_close:.3f}  R Th: {R_on_close:.3f}/{R_off_close:.3f}", 10, 180, s=0.55)

        cv2.imshow("Landmark Smile + Eye State Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        saved = ""
        if key == ord('s'):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join("samples", f"mp_snapshot_{ts}.png")
            cv2.imwrite(out_path, frame)
            saved = out_path
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(),
                    label,
                    f"{score:.3f}" if score is not None else "",
                    f"{th_on_smile:.3f}" if not calibrating else "",
                    f"{th_off_smile:.3f}" if not calibrating else "",
                    L_state if LEAR is not None else "",
                    f"{LEAR:.3f}" if LEAR is not None else "",
                    f"{L_on_close:.3f}" if not calibrating else "",
                    f"{L_off_close:.3f}" if not calibrating else "",
                    R_state if REAR is not None else "",
                    f"{REAR:.3f}" if REAR is not None else "",
                    f"{R_on_close:.3f}" if not calibrating else "",
                    f"{R_off_close:.3f}" if not calibrating else "",
                    saved
                ])
        elif key == ord('q'):
            break

        prev_label = label
        prev_L = L_state
        prev_R = R_state
        frame_idx += 1

cap.release()
cv2.destroyAllWindows()
