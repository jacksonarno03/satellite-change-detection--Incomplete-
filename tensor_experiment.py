import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

image = torch.rand(3, 256, 256)

print("Image shape:", image.shape)
print("Image dimensions:", image.ndim)
print("Total values:", image.numel())

image = image.to(device)

print("Current devices:", image.device)

