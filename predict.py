from PIL import Image
import numpy as np
from typing import Tuple
from ml_controller import MLController

IMAGE_FOLDER = "dataset-dp-svd"
SUBJECT_IDS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15"]

def predict_image(controller: MLController, image_path: str) -> Tuple[str, float]:
    """Run prediction on a single image file using the trained/saved model."""
    with Image.open(image_path) as img:
        image_np = np.array(img.convert("RGB"))
    predicted_label, confidence = controller.predict_image(image_np)
    return predicted_label, confidence

if __name__ == "__main__":
    controller = MLController()
    for subject_id in SUBJECT_IDS:
        image_path = f"{IMAGE_FOLDER}/{subject_id}_1.png"
        predicted_label, confidence = predict_image(controller, image_path)
        print(f"Subject {subject_id}: Predicted label: {predicted_label}, Confidence: {confidence}")