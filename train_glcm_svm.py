from pathlib import Path
import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = (256, 256)
LEVELS = 16
DISTANCES = [1]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPERTIES = ["contrast", "correlation", "energy", "homogeneity"]


def crop_brain_region(gray: np.ndarray) -> np.ndarray:
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return gray[y : y + h, x : x + w]


def resize_with_padding(img: np.ndarray, target_size=(256, 256)) -> np.ndarray:
    h, w = img.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def extract_glcm_features(img_path: Path):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    cropped = crop_brain_region(gray)
    filtered = cv2.GaussianBlur(cropped, (3, 3), 0)
    resized = resize_with_padding(filtered, IMG_SIZE)
    quantized = (resized // 16).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=DISTANCES,
        angles=ANGLES,
        levels=LEVELS,
        symmetric=True,
        normed=True,
    )

    feats = []
    for prop in PROPERTIES:
        vals = graycoprops(glcm, prop)[0]
        feats.extend(vals.tolist())
    return np.array(feats, dtype=np.float64)


def load_split(split_name: str):
    X, y = [], []
    for label in CLASSES:
        folder = BASE_DIR / split_name / label
        files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        for f in files:
            feat = extract_glcm_features(f)
            if feat is not None:
                X.append(feat)
                y.append(label)
    return np.array(X), np.array(y)


def main():
    X_train, y_train = load_split("Training")
    X_test, y_test = load_split("Testing")

    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42),
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi Testing: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    print(cm)

    joblib.dump(model, BASE_DIR / "model_glcm_svm.joblib")
    print("Model baru (16 fitur) berhasil disimpan.")


if __name__ == "__main__":
    main()