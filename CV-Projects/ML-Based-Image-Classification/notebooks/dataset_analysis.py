import sys
from pathlib import Path
import matplotlib.pyplot as plt
from src.dataset import get_class_distribution

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

distribution = get_class_distribution()
class_name = list(distribution.keys())
image_counts = [item["count"] for item in distribution.values()]

plt.figure(figsize=(9, 5))
plt.bar(class_name, image_counts)
plt.title("Flower Dataset Class Distribution")
plt.xlabel("Flower Categories")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.show()
