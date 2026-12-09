# satellite-change-detection--Incomplete-
Python system to track satellite image changes with a focus on environmental impacts of the change using pixel analysis, threshold optimization, and preformance evaluation

Utalizes:
- Pytorch
- NumPy
- Pillow
- Matplatlib
- Pathlib

Works using the EuroSAT database of satellite imagery. Project takes images and processes them and creates a tensor normalization. It then implements a synthetic change to train. Uses a threshold optimization and then evaluates on precision, recall, and F1 scores. 

Current development includes:
- Multitemporal image analysis
- Neural networks
- Semantic segmentation
- Deforestation detection and validation
