from pathlib import Path
import cv2

DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_class_names():
    """
    Returns all class folder names in the dataset.
    """
    class_names = [folder.name for folder in DATASET_DIR.iterdir() if folder.is_dir()]
    return sorted(class_names)


def get_image_paths(class_name):
    """
    Return all supported image paths belonging to a class.
    """
    class_dir = DATASET_DIR / class_name
    if not class_dir.exists() or not class_dir.is_dir():
        raise ValueError(f"Invalid class directory: {class_name}")
    image_paths = [
        image_path
        for image_path in class_dir.iterdir()
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(image_paths)


def count_images():
    """
    Return the number of images available in each class.
    """
    class_names = get_class_names()
    image_counts = {}
    for class_name in class_names:
        image_paths = get_image_paths(class_name)
        image_counts[class_name] = len(image_paths)
    return image_counts


def validate_image(image_path):
    """
    Check whether an image can be successfully opened.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    return True


def find_corrupted_images():
    """
    Find all corrupted or unreadable images across the dataset.
    """
    corrupted_images = []
    for class_name in get_class_names():
        image_paths = get_image_paths(class_name)
        for image_path in image_paths:
            if not validate_image(image_path):
                corrupted_images.append(image_path)
    return corrupted_images


def get_class_distribution():
    """
    Calculate the percentage distribution of images across all classes.
    """
    image_counts = count_images()
    total_images = sum(image_counts.values())
    distribution = {}
    for class_name, count in image_counts.items():
        percentage = (count / total_images) * 100
        distribution[class_name] = {"count": count, "percentage": round(percentage, 2)}
    return distribution
