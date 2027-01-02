from src.dataset import (
    get_class_names,
    get_image_paths,
    count_images,
    validate_image,
    find_corrupted_images,
    get_class_distribution,
)


def test_get_class_names():
    class_names = get_class_names()
    expected = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
    assert class_names == expected


def test_get_image_paths():
    for class_name in get_class_names():
        image_paths = get_image_paths(class_name)
        assert len(image_paths) > 0
        for image_path in image_paths:
            assert image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def test_count_images():
    image_counts = count_images()
    assert len(image_counts) == 5
    for count in image_counts.values():
        assert count > 0


def test_validate_image():
    image_path = get_image_paths(get_class_names()[0])[0]
    assert validate_image(image_path) is True


def test_invalid_image():
    invalid_path = "non_existing_image.jpg"
    assert validate_image(invalid_path) is False


def test_find_corrupted_images():
    corrupted_images = find_corrupted_images()
    assert isinstance(corrupted_images, list)


def test_class_distribution():
    distribution = get_class_distribution()
    assert len(distribution) == 5
    total_percentage = sum(item["percentage"] for item in distribution.values())
    assert 99.9 <= total_percentage <= 100.1
    for item in distribution.values():
        assert item["count"] > 0
        assert 0 <= item["percentage"] <= 100
