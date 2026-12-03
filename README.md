<<<<<<< HEAD
# age_gender_dl
age and gender prediction using deep leeerning nural network and flask api and flutter application 
=======
# Age & Gender AI

Estimates a person's age and gender from a face photo. A PyTorch CNN does the prediction, a Flask API serves it, and a Flutter app (mobile/web) is the front end. A webcam script is also included for live testing.

## Project structure

| File | Purpose |
|---|---|
| `model.py` | `AgeGenderCNN`: CNN with an age head (regression) and a gender head (2 classes) |
| `dataset_class.py` | `FaceDataset`: loads images from `dataset/` and reads labels from filenames |
| `train.py` | Trains the model, evaluates each epoch, saves the weights |
| `predict_webcam.py` | Live webcam demo with face detection and averaged measurements |
| `App.py` | Flask API exposing `POST /predict` |
| `main.dart` | Flutter client that uploads a photo and shows the result |
| `age_gender_model_30epoch.pth` | Trained weights |

## How it works

```
dataset/ -> FaceDataset -> train.py + AgeGenderCNN -> .pth weights
                                                         |
                                   +---------------------+--------------------+
                           predict_webcam.py                               App.py
                                                                             |
                                                                      Flutter app
```

## Setup

```bash
pip install torch opencv-python numpy flask flask-cors
```

For the Flutter app, add `http` and `image_picker` to `pubspec.yaml`.

## Dataset

Put face images in a folder named `dataset/`. Each filename must start with:

```
<age>_<gender>_...
```

For example `25_0_0_20170104.jpg`, where gender is `0` = male and `1` = female (UTKFace convention). Files that don't match are skipped automatically.

## Training

```bash
python train.py
```

- 80/20 train/test split (seed 42), batch size 32, Adam (lr 0.001)
- Loss: `L1(age) / 10 + CrossEntropy(gender)`
- Prints test age MAE and gender accuracy each epoch
- Saves weights to `age_gender_model.pth`. Rename or edit the path in `App.py` and `predict_webcam.py` to match.

## Running the API

```bash
python App.py
```

The server listens on `0.0.0.0:5000`.

**`POST /predict`**
- Body: multipart form with an image in the `photo` field (max 10 MB)
- The largest face is detected and cropped (10% margin). If no face is found, the whole image is used.

Example response:

```json
{ "age": 27.4, "gender": "Female", "face_detected": true }
```

Errors: `400` invalid or missing image, `413` file too large, `500` server error.

## Running the webcam demo

```bash
python predict_webcam.py
```

Press **SPACE** to take 30 measurements (median age, averaged gender probability). Press **q** or **Esc** to quit.

## Running the Flutter app

Start the API first, then:

```bash
flutter run                                           # Chrome / desktop / Android emulator
flutter run --dart-define=API=http://<YOUR_PC_IP>:5000   # real phone on the same Wi-Fi
```

## Notes

- Results are AI estimates and may not be accurate.
- Keep preprocessing identical everywhere: RGB, 128x128, pixel values scaled to 0-1.
>>>>>>> master
