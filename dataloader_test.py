from torch.utils.data import DataLoader
from dataset import SARPretrainDataset

dataset = SARPretrainDataset(
    lr_dir="data/patches/pretrain/lr",
    hr_dir="data/patches/pretrain/hr"
)

loader = DataLoader(
    dataset,
    batch_size=16,   # paper uses 128, start small
    shuffle=True
)

lr_batch, hr_batch = next(iter(loader))

print("LR batch:", lr_batch.shape)
print("HR batch:", hr_batch.shape)
