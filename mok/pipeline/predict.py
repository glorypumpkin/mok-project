from PIL import Image
import numpy as np
from typing import Tuple
from mok.pipeline.ml_controller import MLController
import matplotlib.pyplot as plt
import argparse

SUBJECT_IDS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15"]

def predict_image(controller: MLController, image_path: str) -> Tuple[str, float]:
    """Run prediction on a single image file using the trained/saved model."""
    with Image.open(image_path) as img:
        image_np = np.array(img.convert("RGB"))
    predicted_label, confidence = controller.predict_image(image_np)
    return predicted_label, confidence

def plot_predictions(validation_results: list) -> None:

    plt.figure(figsize=(10, 4))
    # Create a bar chart of the validation results
    success_results = [1 if result["predicted_label"] else 0 for result in validation_results]
    failure_results = [0 if result["predicted_label"] else 1 for result in validation_results]
    confidence_results = [float(result["confidence"]) for result in validation_results]

    plt.ylim(min(confidence_results) - 0.01, max(confidence_results) + 0.01)
    plt.plot(range(len(validation_results)), confidence_results, color="blue")
    plt.bar(range(len(success_results)), success_results, color="green")
    plt.bar(range(len(failure_results)), failure_results, bottom=success_results, color="red")

    plt.legend(["Confidence", "Success", "Failure"])
    plt.title("Validation Results")
    plt.xlabel("Subject ID")
    plt.ylabel("Confidence")    

    # Save the plot to a file
    plt.savefig("data/results/validation_results.png")
    plt.close()   

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, choices=["peep", "k_same_pixel", "dp_svd"], default="peep")
    args = parser.parse_args()
    if args.method == "peep":
        IMAGE_FOLDER = "datasets/peep"
    elif args.method == "k_same_pixel":
        IMAGE_FOLDER = "datasets/k_same_pixel_faces"
    elif args.method == "dp_svd":
        IMAGE_FOLDER = "datasets/dp_svd"
    else:
        raise ValueError(f"Invalid method: {args.method}")

    controller = MLController()
    validation_results = []
    for subject_id in SUBJECT_IDS:
        image_path = f"{IMAGE_FOLDER}/{subject_id}_1.png"
        predicted_label, confidence = predict_image(controller, image_path)
        confidenceToFloat = float(confidence)
        validation_results.append({"predicted_label": predicted_label == subject_id, "confidence": f"{confidenceToFloat:.4f}"})
        print(f"Validation result for {subject_id}: {predicted_label == subject_id}")
        print(f"Predicted label: {predicted_label}, Confidence: {confidenceToFloat:.4f}")
        
    print(f"Validation results: {validation_results}")
    plot_predictions(validation_results)