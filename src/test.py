from load_data import RoadDataset

dataset = RoadDataset("data/train")

print("Total Samples:", len(dataset))

image, mask = dataset[0]

print("Image Shape:", image.shape)
print("Mask Shape:", mask.shape)