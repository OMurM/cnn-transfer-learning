import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from typing import Tuple

class CIFAR10DataLoader:
    def __init__(self, batch_size=128, num_workers=4):
        self.batch_size  = batch_size
        self.num_workers = num_workers
        self.root_dir    = './data'
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                           'dog', 'frog', 'horse', 'ship', 'truck']

        print("Descargando Datos")
        torchvision.datasets.CIFAR10(root=self.root_dir, train=True, download=True)
        torchvision.datasets.CIFAR10(root=self.root_dir, train=False, download=True)
        print("Datos descargados")

    def get_loaders(self, input_size=32, augment=False) -> Tuple[DataLoader, DataLoader]:
        # Input size de 32 o 244
        
        if augment:
            transform_train = transforms.Compose([
                transforms.RandomCrop(input_size, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.Resize(input_size),
                transforms.ToTensor(),
                transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
            ])
        else:
            transform_train = transforms.Compose([
                transforms.Resize(input_size),
                transforms.ToTensor(),
                transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
            ])

        transforms_test = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
        ])

        train_ds = torchvision.datasets.CIFAR10(self.root_dir, train=True, transform=transform_train)
        test_ds  = torchvision.datasets.CIFAR10(self.root_dir, train=False, transform=transforms_test)

        return (DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers),
                DataLoader(test_ds, batch_size=self.batch_size, shuffle=False,num_workers=self.num_workers))
    

