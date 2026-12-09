import torch

image1 = torch.rand(3, 256, 256)
image2 = torch.rand(3, 256, 256)

def detect_change(image1, image2, threshold):
    mean_difference = torch.abs(image1 - image2).mean(dim=0)
    return (mean_difference > threshold).int()

result = detect_change(image1, image2, 0.3)

print(result)
print(result.shape)