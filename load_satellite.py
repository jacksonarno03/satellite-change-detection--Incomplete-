from PIL import Image
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

base_dir = Path(__file__).resolve().parent

image_path = base_dir / "EuroSAT_RGB" / "Forest" / "Forest_1.jpg"

image = Image.open(image_path)

print("Image size:", image.size)
print("Image mode:", image.mode)

print("=" * 50)

image_array = np.array(image)

image_tensor = torch.from_numpy(image_array)

image_tensor = image_tensor.permute(2, 0, 1)

print("NumPy shape:", image_array.shape)
print("Tensor shape:", image_tensor.shape)

print("=" * 50)

image_tensor = image_tensor.float() / 255.0

print("Minimum:", image_tensor.min())
print("Maximum:", image_tensor.max())

print("=" * 50)

display_image = image_tensor.permute(1, 2, 0)



modified_image = image_tensor.clone()

modified_image[:, 20:40, 20:40] = 1.0

def detect_change(image1, image2, threshold):
    mean_difference = torch.abs(image1 - image2).mean(dim=0)
    return (mean_difference > threshold).int()

change_mask = detect_change(image_tensor, modified_image, 0.3)

print("Changed pixels detected:", change_mask.sum().item())

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image_tensor.permute(1, 2, 0))
axes[0].set_title("Original Image")

axes[1].imshow(modified_image.permute(1, 2, 0))
axes[1].set_title("Modified Image")

axes[2].imshow(change_mask, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Detected Changes")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("=" * 50)

ground_truth = torch.zeros(64, 64)

ground_truth[20:40, 20:40] = 1

print("Ground truth shape:", ground_truth.shape)
print("Actual changed pixels:", ground_truth.sum().item())

correct_pixels = (change_mask == ground_truth).sum().item()
print("Correct predictions:", correct_pixels)

print("=" * 50)

def evaluate_model(ground_truth, change_mask):

    true_positives = ((ground_truth == 1) & (change_mask == 1)).sum().item()

    false_positives = ((ground_truth == 0) & (change_mask == 1)).sum().item()

    false_negatives = ((ground_truth == 1) & (change_mask == 0)).sum().item()

    total_actual_changes = true_positives + false_negatives

    if total_actual_changes > 0:
        recall = true_positives / total_actual_changes
    else:
        recall = 0.0

    predicted_changes = true_positives + false_positives

    if predicted_changes > 0:
        precision = true_positives / predicted_changes
    else:
        precision = 0.0

    if recall + precision > 0:
        f1_score = 2 * ((precision * recall) / (precision + recall))
    else:
        f1_score = 0

    return {
        "True Positives": true_positives,
        "False Positives": false_positives,
        "False Negatives": false_negatives,
        "Recall": recall,
        "Precision": precision,
        "F1 Score": f1_score
    }

def grid_search(image1, image2, ground_truth):
    thresholds = [
        0.1, 0.2, 0.3,
        0.4, 0.5, 0.6,
        0.7, 0.8, 0.9
    ]

    results = []

    for threshold in thresholds:
        change_mask = detect_change(image1, image2, threshold)
        metrics = evaluate_model(ground_truth, change_mask)
        metrics["Threshold"] = threshold
        results.append(metrics)
    max_f1 = max(results, key=lambda x: x["F1 Score"])
    return results, max_f1

results, best_result = grid_search(image_tensor, modified_image, ground_truth)

for result in results:
    print(result)

print("\nBest Preforming Threshold:")
print(best_result)

