from dataset import SARPretrainDataset

dataset = SARPretrainDataset(
    lr_dir="data/patches/pretrain/lr",
    hr_dir="data/patches/pretrain/hr"
)

print("Number of samples:", len(dataset))

lr, hr = dataset[0]
print("LR shape:", lr.shape)
print("HR shape:", hr.shape)
