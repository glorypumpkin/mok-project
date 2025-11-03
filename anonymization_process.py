import os
from PIL import Image
from image_preprocessing import preprocess_image
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
from eigenfaces import EigenfaceGenerator
from noise_generator import NoiseGenerator
import matplotlib.pyplot as plt
import base64
import io
from utils_image import pillow_image_to_bytes, numpy_image_to_pillow

# Path to the folder containing the images
# every subject has 11 images
# the images are in the format "subject00.emotion.png"
FOLDER_PATH = "dataset-yalefaces" 
IMAGE_SIZE = (100, 100)
OUTPUT_FOLDER = "dataset-reconstructed"

def preprocess_images_yalefaces(folder_path: str) -> Tuple[Dict[str, List[Dict[str, Any]]], Tuple[int, int]]:
    # get all the images in the folder
    images = os.listdir(folder_path)
    image_groups: Dict[str, List[Dict[str, Any]]] = {} 
    processed_count = 0
    # for each image, get the subject name
    for image in images:
        # print(f"Processing image: {image}")
        # get the subject id from the image name, the format is "subject00.emotion.png"
        subject_id = image.split(".")[0].split("subject")[1]
        # print(f"Subject id: {subject_id}")
        with Image.open(os.path.join(folder_path, image)) as img:
            preprocessed_image = preprocess_image(img.convert("RGB"), IMAGE_SIZE, create_flattened=True)
        if preprocessed_image and 'grayscale_image' in preprocessed_image:
            preprocessed_image['imageId'] = subject_id
            # print("Preprocessed image: ", preprocessed_image)
            image_groups.setdefault(subject_id, []).append(preprocessed_image)
            processed_count += 1
    if processed_count != len(images):
        print(f"Processed {processed_count} images, but found {len(images)} images")
    return dict[str, List[Dict[str, Any]]](image_groups), (processed_count, len(images))


def create_eigenfaces(flattened_images: np.ndarray, n_components: int):
    print(f"Creating eigenfaces with PCA for {len(flattened_images)} images with {n_components} components...")
    eigenfaces_generator = EigenfaceGenerator(flattened_images, n_components)
    try:
        eigenfaces_generator.generate()
        pca_object = eigenfaces_generator.get_pca_object() # PCA object is used to project the images onto the eigenface space
        eigenvectors = pca_object.components_ # eigenvectors are the principal components
        projection = pca_object.transform(flattened_images) # projection is the images in the eigenface space
        return eigenvectors, projection, pca_object
    except Exception as e:
        print(f"Error creating eigenfaces: {e}")
        return None, None, None
    
def add_noise(eigen_elements: np.ndarray, epsilon: float, sensitivity: float = 1.0):
    """
    Adds Laplacian noise to the eigen_elements to ensure differential privacy.
    """
    if epsilon <= 0:
        raise ValueError("Epsilon must be greater than 0")
    if sensitivity <= 0:
        raise ValueError("Sensitivity must be greater than 0")
    noise_generator = NoiseGenerator(eigen_elements, epsilon)
    try:
        noise_generator.normalize_images()
        noise_generator.add_laplace_noise(sensitivity)
        noised_eigen_elements = noise_generator.get_noised_eigenfaces()
        return noised_eigen_elements
    except Exception as e:
        print(f"Error adding noise: {e}")
        return None

def run_reconstruction(
    pca: Optional[Any],
    noised_projection: Optional[np.ndarray],
    target_image_size: Tuple[int, int],
    noised_eigenvectors: Optional[np.ndarray] = None,
) -> List[Optional[str]]:
    """
    Reconstructs images from the noised projection.
    If `noised_eigenvectors` is provided, it uses them instead of the PCA's original components.
    """
    if pca is None:
        print("Missing PCA object for reconstruction.")
        return []
    if noised_projection is None or noised_projection.size == 0:
        print("Missing or empty noised projection.")
        return []
    if noised_eigenvectors is None or noised_eigenvectors.size == 0:
        print("Missing or empty noised eigenvectors.")
        return []

    reconstructed_images_b64 = []
    try:

        print(
            f"Reconstructing using noised projections {noised_projection.shape} "
            f"and noised eigenvectors {noised_eigenvectors.shape}..."
        )
        if pca.mean_.ndim == 1:
            mean_face = pca.mean_[None, :]  # make it 2D
        else:
            mean_face = pca.mean_
        reconstructions_flat = mean_face + np.dot(noised_projection, noised_eigenvectors)

        print(f"Inverse transform (manual or PCA) completed. Shape: {reconstructions_flat.shape}")

        # --- convert reconstructed arrays to base64 images ---
        expected_shape_hw = (target_image_size[1], target_image_size[0])
        for recon_flat in reconstructions_flat:
            try:
                if recon_flat.size != expected_shape_hw[0] * expected_shape_hw[1]:
                    print(
                        f"Flattened reconstructed image size ({recon_flat.size}) "
                        f"does not match expected size {expected_shape_hw[0] * expected_shape_hw[1]}."
                    )
                    reconstructed_images_b64.append(None)
                    continue

                pil_img = numpy_image_to_pillow(recon_flat, resized_size=expected_shape_hw)
                b64_img = pillow_image_to_bytes(pil_img)
                reconstructed_images_b64.append(b64_img)
            except Exception as e:
                print(f"Reconstruction conversion failure: {e}", exc_info=True)
                reconstructed_images_b64.append(None)

    except Exception as recon_err:
        print(f"Error during reconstruction: {recon_err}", exc_info=True)
        num_images_expected = noised_projection.shape[0]
        return [None] * num_images_expected

    print(f"{len(reconstructed_images_b64)} reconstructed images prepared.")
    return reconstructed_images_b64  

def save_images(images: List[Optional[str]], subject_id: str):
    """
    Saves the images to the output folder.
    """
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
    saved_count = 0
    for image_index, image in enumerate(images):
        if image is not None:
            img_bytes = base64.b64decode(image)
            img = Image.open(io.BytesIO(img_bytes))
            filename = f"{subject_id}_{image_index+1}.png"
            full_path = os.path.join(OUTPUT_FOLDER, filename)
            img.save(full_path)
            saved_count += 1
    print(f"Images saved to {OUTPUT_FOLDER}")
    print(f"{saved_count} images saved")

if __name__ == "__main__":
    print("Starting anonymization process...")

    print("Preprocessing images...")
    image_groups, (processed_count, total_images_count) = preprocess_images_yalefaces(folder_path=FOLDER_PATH)
    # print(f"Image groups: {image_groups}")
    print(f"Out of {total_images_count} images, {processed_count} were successfully preprocessed")
    
    print("Starting PEEP (Privacy using Eigenface Perturbation)...")
    n_components_ratio = 0.7
    epsilon_projection = 8.0
    epsilon_eigenvectors = 8.0

    for subject_id, images in image_groups.items():
        flattened_images = [image['flattened_image'] for image in images] # list of flattened images for the subject
        # print(f"Flattened images for subject {subject_id}: {flattened_images}")
        flattened_images_array = np.array(flattened_images, dtype=np.float32)
        n_samples, n_features = flattened_images_array.shape
        print(f"Number of samples for subject {subject_id}: {n_samples}")
        print(f"Number of features for subject {subject_id}: {n_features}")
        n_components = min(max(1, int(n_components_ratio * n_samples)), n_features) # number of components to keep
        print(f"Number of components to keep for subject {subject_id}: {n_components}")
        eigenvectors, projection, pca_object = create_eigenfaces(flattened_images_array, n_components)

        if eigenvectors is not None and projection is not None and pca_object is not None:
            print(f"Eigenfaces for subject {subject_id} created successfully") # 8 eigenfaces were created, 11 images were projected onto the eigenface space
        else:
            print(f"Error creating eigenfaces for subject {subject_id}")
            continue
        
        print("Adding Laplacian noise to the projection and eigenvectors to ensure differential privacy...")
        noised_projection = add_noise(projection, epsilon=epsilon_projection)
        noised_eigenvectors = add_noise(eigenvectors, epsilon=epsilon_eigenvectors)

        print(f"Noised projection for subject {subject_id}: {noised_projection}")
        print(f"Noised eigenvectors for subject {subject_id}: {noised_eigenvectors}")

        if noised_projection is not None and noised_eigenvectors is not None:
            print(f"Noised projection for subject {subject_id} created successfully")
            print(f"Noised eigenvectors for subject {subject_id} created successfully")
        else:
            print(f"Error adding noise to the projection or eigenvectors for subject {subject_id}")
            continue
        
        print("Reconstructing the images from the noised projection and eigenvectors...")
        reconstructed_images = run_reconstruction(pca_object, noised_projection, IMAGE_SIZE, noised_eigenvectors)
        if reconstructed_images is not None:
            print(f"Reconstructed images for subject {subject_id} created successfully")
        else:
            print(f"Error reconstructing images for subject {subject_id}")
            continue
        print("Saving the reconstructed images...")
        save_images(reconstructed_images, subject_id)

    print("Anonymization process completed successfully")



        
 




