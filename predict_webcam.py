import cv2
import torch
import statistics
from model import AgeGenderCNN

model = AgeGenderCNN()
model.load_state_dict(torch.load("age_ge nder_model_30epoch.pth", map_location="cpu"))
model.eval()

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def predict(face_bgr):
    face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (128, 128))
    face = face / 255.0
    t = torch.tensor(face, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    batch = torch.cat([t, torch.flip(t, dims=[3])])   # original + mirrored

    with torch.no_grad():
        age_out, gender_out = model(batch)

    age = age_out.mean().item()
    female_prob = torch.softmax(gender_out, dim=1)[:, 1].mean().item()
    return age, female_prob

WINDOW = "Age and Gender (SPACE = measure, q/Esc = quit)"
N_SAMPLES = 30

state = "live"        # live -> measuring -> done
ages, females = [], []
result = None

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Cannot open webcam")
cv2.namedWindow(WINDOW)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        label = ""
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if state == "measuring":
                m = int(0.1 * w)
                x1, y1 = max(0, x - m), max(0, y - m)
                x2, y2 = min(frame.shape[1], x + w + m), min(frame.shape[0], y + h + m)
                a, f = predict(frame[y1:y2, x1:x2])
                ages.append(a)
                females.append(f)
                label = f"Measuring {len(ages)}/{N_SAMPLES}"

                if len(ages) >= N_SAMPLES:
                    avg_f = sum(females) / len(females)
                    gender = "Female" if avg_f > 0.5 else "Male"
                    conf = max(avg_f, 1 - avg_f) * 100
                    result = (gender, int(round(statistics.median(ages))), conf)
                    state = "done"
            elif state == "done" and result:
                label = f"{result[0]} ({result[2]:.0f}%), age {result[1]}"
            else:
                label = "Press SPACE to measure"

            cv2.putText(frame, label, (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No face found", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord(' '):                 # start a new measurement
            state = "measuring"
            ages, females = [], []
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)