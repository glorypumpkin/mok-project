import numpy as np
from PIL import Image


def flatten_image(img: Image.Image) -> np.ndarray:
    """
    Flattens an image (PIL or NumPy array) into a 1D vector.

    Args:
        img (PIL.Image.Image or np.ndarray): Image to flatten.

    Returns:
        np.ndarray: Flattened image.
    """
    if isinstance(img, Image.Image):
        img = np.array(img)
    return img.flatten()


def preprocess_image(img: Image.Image, resize_size: tuple, create_grayscale: bool = True,
                     create_normalized: bool = True, create_flattened: bool = True) -> dict:
    """
    Preprocesses an image by resizing it and applying various conversions.

    Args:
        img (PIL.Image.Image): Source image.
        resize_size (tuple): Target size (width, height).
        create_grayscale (bool, optional): Convert to grayscale. Default: True.
        create_normalized (bool, optional): Normalize pixels to the [0, 1] range. Default: True.
        create_flattened (bool, optional): Flatten the image. Default: True.

    Returns:
        dict: Dictionary containing the preprocessed versions of the image.
    """
    try:
        processed_data = {}
        resized_img = img.resize(resize_size)
        if resized_img.size != resize_size:
            print(f"ERROR: Incorrect resize: {resized_img.size} instead of {resize_size}")
            return {}
        processed_data['resized_image'] = resized_img

        # Grayscale conversion
        if create_grayscale:
            grayscale_img = resized_img.convert("L")
            processed_data['grayscale_image'] = grayscale_img
        else:
            grayscale_img = resized_img

        # Normalization
        if create_normalized:
            normalized_img = np.array(grayscale_img) / 255.0
            processed_data['normalized_image'] = normalized_img
        else:
            normalized_img = np.array(grayscale_img)

        # Flattening
        if create_flattened:
            flattened_image = normalized_img.flatten()
            processed_data['flattened_image'] = flattened_image

        return processed_data

    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return {}
