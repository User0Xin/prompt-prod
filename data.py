from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


def get_client_loader(client_id, num_clients, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor()
    ])

    dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )

    idxs = np.array_split(range(len(dataset)), num_clients)[client_id]
    subset = Subset(dataset, idxs)

    return DataLoader(subset, batch_size=batch_size, shuffle=True)


def get_test_loader(batch_size=64):
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor()
    ])

    testset = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    return DataLoader(testset, batch_size=batch_size, shuffle=False)
