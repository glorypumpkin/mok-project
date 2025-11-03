from PIL import Image
import numpy as np
from typing import Tuple
from ml_controller import MLController

def predict_image(controller: MLController, image_path: str) -> Tuple[str, float]:
    """Run prediction on a single image file using the trained/saved model."""
    with Image.open(image_path) as img:
        image_np = np.array(img.convert("RGB"))
    predicted_label, confidence = controller.predict_image(image_np)
    return predicted_label, confidence

if __name__ == "__main__":
    controller = MLController()
    image_path = "dataset-reconstructed/16_12.png"
    predicted_label, confidence = predict_image(controller, image_path)
    print(f"Predicted label: {predicted_label}, Confidence: {confidence}")