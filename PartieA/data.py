# charger et preparer les images de Fashion-MNIST pour l'entrainement et le test
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

ALL_NAMES = [
    "T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Sneaker", "Sac", "Bottine"
]

# Configuration par défaut : 5 classes
CLASSES_KEEP = [0, 1, 3, 7, 8]
CLASS_NAMES = [ALL_NAMES[c] for c in CLASSES_KEEP]
NUM_CLASSES = len(CLASSES_KEEP)


class FashionSubset(Dataset):
    """Sous-ensemble de Fashion-MNIST avec labels remappés en 0..K-1."""

    def __init__(
        self,
        root="./data",
        train=True,
        per_class=4000,
        classes=CLASSES_KEEP
    ):
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        base = datasets.FashionMNIST(
            root,
            train=train,
            download=True,
            transform=tfm
        )

        indices, labels = [], []

        for new_label, old_label in enumerate(classes):
            idx = (
                (base.targets == old_label)
                .nonzero(as_tuple=True)[0][:per_class]
            )

            indices.extend(idx.tolist())
            labels.extend([new_label] * len(idx))

        self.base = base
        self.indices = indices
        self.labels = labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, _ = self.base[self.indices[i]]
        return img, self.labels[i]


def get_dataloader(
    batch_size=128,
    per_class=4000,
    train=True,
    classes=CLASSES_KEEP
):
    ds = FashionSubset(
        train=train,
        per_class=per_class,
        classes=classes
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        drop_last=train
    )
