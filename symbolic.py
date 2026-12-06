import cv2
import numpy as np
from pathlib import Path


def predict_direction(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect edges
    edges = cv2.Canny(gray, 50, 150)

    height, width = edges.shape

    # Only look at the lower 60% of the image
    roi = edges[int(height * 0.4):, :]

    # Divide the image into 3 regions
    third = width // 3

    left = roi[:, :third]
    center = roi[:, third:2 * third]
    right = roi[:, 2 * third:]

    # Calculate edge density in each region
    left_density = np.count_nonzero(left) / left.size
    center_density = np.count_nonzero(center) / center.size
    right_density = np.count_nonzero(right) / right.size

    densities = {
        "Left": left_density,
        "Straight": center_density,
        "Right": right_density
    }

    # Fewer edges = more open space
    prediction = min(densities, key=densities.get)

    return prediction, densities


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2:
        print("Usage: python3 symbolic.py [image_path]")
        sys.exit(1)

    image_path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("test_sample.jpg")

    result = predict_direction(image_path)

    if result is None:
        print("Could not open image.")
        sys.exit(1)

    prediction, densities = result

    print("Image:", image_path.name)
    print("Prediction:", prediction)
    print("Edge densities:")
    print(f"  Left: {densities['Left']:.6f}")
    print(f"  Straight: {densities['Straight']:.6f}")
    print(f"  Right: {densities['Right']:.6f}")

