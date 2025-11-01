import os
import sys
import io
import base64
import argparse
from typing import Tuple

import numpy as np
from PIL import Image

# Import modules from the project
import anonymization_process as ap
from data_loader import load_anonymized_images_flat, load_label_encoder
from ml_controller import MLController


def run_anonymization(
    input_dir: str,
    output_dir: str,
    image_size: Tuple[int, int] = (100, 100),
    n_components_ratio: float = 0.8,
    epsilon_projection: float = 4.0,
    epsilon_eigenvectors: float = 4.0,
) -> None:
    """Run the anonymization (PEEP) pipeline and save reconstructed images.

    This reuses functions from anonymization_process and overrides its module-level
    configuration for image size and output directory at runtime.
    """
    # Ensure output directory exists and configure anonymization module constants
    os.makedirs(output_dir, exist_ok=True)
    ap.OUTPUT_FOLDER = output_dir
    ap.IMAGE_SIZE = image_size

    print("Preprocessing images for anonymization...")
    image_groups, (processed_count, total_images_count) = ap.preprocess_images_yalefaces(folder_path=input_dir)
    print(f"Out of {total_images_count} images, {processed_count} were successfully preprocessed")

    for subject_id, images in image_groups.items():
        flattened_images = [image_dict['flattened_image'] for image_dict in images]
        flattened_images_array = np.array(flattened_images, dtype=np.float32)
        n_samples, n_features = flattened_images_array.shape

        n_components = min(max(1, int(n_components_ratio * n_samples)), n_features)

        eigenvectors, projection, pca_object = ap.create_eigenfaces(flattened_images_array, n_components)
        if eigenvectors is None or projection is None or pca_object is None:
            print(f"Error creating eigenfaces for subject {subject_id}; skipping.")
            continue

        noised_projection = ap.add_noise(projection, epsilon=epsilon_projection)
        noised_eigenvectors = ap.add_noise(eigenvectors, epsilon=epsilon_eigenvectors)
        if noised_projection is None or noised_eigenvectors is None:
            print(f"Error adding noise for subject {subject_id}; skipping.")
            continue

        reconstructed_images = ap.run_reconstruction(
            pca_object,
            noised_projection,
            ap.IMAGE_SIZE,
            noised_eigenvectors,
        )
        if not reconstructed_images:
            print(f"Error reconstructing images for subject {subject_id}; skipping.")
            continue

        ap.save_images(reconstructed_images, subject_id)

    print("Anonymization process completed.")


def run_training(
    data_dir: str,
    img_width: int = 100,
    img_height: int = 100,
) -> MLController:
    """Load anonymized images and run the ML training pipeline."""
    X, y, label_encoder = load_anonymized_images_flat(
        data_dir=data_dir,
        img_width=img_width,
        img_height=img_height,
        color_mode='grayscale',
    )
    if X is None or y is None or label_encoder is None:
        raise RuntimeError("Failed to load anonymized images for training.")

    controller = MLController(data=(X, y, label_encoder))
    controller.prepare_data()
    controller.create_model()
    controller.train_model()
    return controller


def save_evaluation_artifacts(output: dict, save_dir: str, model_name: str) -> None:
    """Persist evaluation artifacts (report image, curves, confusion matrix)."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        # Save classification report image (base64 -> PNG)
        report_b64 = output.get("classification_report")
        if report_b64:
            report_path = os.path.join(save_dir, f"{model_name}_classification_report.png")
            with open(report_path, "wb") as f:
                f.write(base64.b64decode(report_b64))
            print(f"Saved classification report: {report_path}")

        # Save training curves image (if provided)
        curves_img = output.get("curves")
        if curves_img is not None and isinstance(curves_img, Image.Image):
            curves_path = os.path.join(save_dir, f"{model_name}_training_curves.png")
            try:
                curves_img.save(curves_path)
                print(f"Saved training curves image: {curves_path}")
            except Exception as e:
                print(f"Could not save curves image: {e}")

        # Save confusion matrix as CSV
        cm = output.get("confusion_matrix")
        if cm is not None:
            cm_csv_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.csv")
            try:
                np.savetxt(cm_csv_path, cm, fmt="%d", delimiter=",")
                print(f"Saved confusion matrix CSV: {cm_csv_path}")
            except Exception as e:
                print(f"Could not save confusion matrix CSV: {e}")
    except Exception as e:
        print(f"Error while saving evaluation artifacts: {e}")


def predict_single_image(controller: MLController, image_path: str) -> Tuple[str, float]:
    """Run prediction on a single image file using the trained/saved model."""
    with Image.open(image_path) as img:
        image_np = np.array(img.convert("RGB"))
    predicted_label, confidence = controller.predict_image(image_np)
    return predicted_label, confidence


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: anonymize images then train the model."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=ap.FOLDER_PATH if hasattr(ap, "FOLDER_PATH") else "dataset-yalefaces",
        help="Directory containing original images to anonymize (subjects grouped or flat).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=ap.OUTPUT_FOLDER if hasattr(ap, "OUTPUT_FOLDER") else "dataset-reconstructed",
        help="Directory where anonymized images will be saved.",
    )
    parser.add_argument(
        "--img-width",
        type=int,
        default=100,
        help="Target image width (pixels).",
    )
    parser.add_argument(
        "--img-height",
        type=int,
        default=100,
        help="Target image height (pixels).",
    )
    parser.add_argument(
        "--n-components-ratio",
        type=float,
        default=0.8,
        help="Ratio of PCA components to keep relative to per-subject sample count.",
    )
    parser.add_argument(
        "--epsilon-projection",
        type=float,
        default=1.0,
        help="Differential privacy epsilon for the noised projection.",
    )
    parser.add_argument(
        "--epsilon-eigenvectors",
        type=float,
        default=25.0,
        help="Differential privacy epsilon for the noised eigenvectors.",
    )
    parser.add_argument(
        "--predict-image",
        type=str,
        default=None,
        help="Optional: path to an image to predict after training.",
    )

    args = parser.parse_args()

    image_size = (args.img_width, args.img_height)

    print("\n=== STEP 1/2: Anonymization ===")
    run_anonymization(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        image_size=image_size,
        n_components_ratio=args.n_components_ratio,
        epsilon_projection=args.epsilon_projection,
        epsilon_eigenvectors=args.epsilon_eigenvectors,
    )

    print("\n=== STEP 2/2: Training ===")
    controller = run_training(
        data_dir=args.output_dir,
        img_width=args.img_width,
        img_height=args.img_height,
    )

    # Display evaluation summary and save artifacts
    if controller.output_train:
        eval_obj = controller.output_train.get("evaluation", {})
        acc = eval_obj.get("accuracy")
        loss = eval_obj.get("loss")
        if acc is not None and loss is not None:
            print(f"\nEvaluation — accuracy: {acc:.4f}, loss: {loss:.4f}")
        save_evaluation_artifacts(
            controller.output_train,
            controller._model_save_dir,
            controller.MODEL_NAME,
        )

    print("\nTraining completed.")
    print(f"Model artifacts directory: {controller._model_save_dir}")

    # Optional single-image prediction
    if args.predict_image:
        try:
            label, conf = predict_single_image(controller, args.predict_image)
            print(f"\nPrediction for '{args.predict_image}': {label} ({conf*100:.2f}%)")
        except Exception as e:
            print(f"Prediction failed for {args.predict_image}: {e}")


if __name__ == "__main__":
    main()


