import numpy as np
import torch
import matplotlib.pyplot as plt
from dataset import SARPretrainDataset
from model_soan import SOAN_SR



dataset = SARPretrainDataset(
    lr_dir="data/patches/pretrain/lr",
    hr_dir="data/patches/pretrain/hr"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SOAN_SR(num_blocks=8).to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

lr, hr = dataset[0]
lr = lr.unsqueeze(0).to(device)

with torch.no_grad():
    sr = model(lr).squeeze().cpu().numpy()

bicubic = torch.nn.functional.interpolate(
    lr, scale_factor=2, mode="bicubic", align_corners=False
).squeeze().cpu().numpy()

hr = hr.squeeze().numpy()

plt.figure(figsize=(12,4))

plt.subplot(1,4,1)
plt.imshow(lr.squeeze().cpu().numpy(), cmap="gray")
plt.title("LR Input")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(bicubic, cmap="gray")
plt.title("Bicubic")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(sr, cmap="gray")
plt.title("SR Output")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(hr, cmap="gray")
plt.title("HR Ground Truth")
plt.axis("off")

plt.show()
