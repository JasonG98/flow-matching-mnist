from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloader(root: str, batch_size: int, train: bool = True, num_workers: int = 4):
    """获取 MNIST 数据加载器.

    图像被展平为 (784,) 并归一化到 [-1, 1].
    """
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.MNIST(root=root, train=train, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers)
    return loader
