import os
import sys
sys.path.insert(0, '/content/drive/MyDrive/Self-Supervised-Learning')

import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.simclr import SimCLR
from losses.nt_xent import NTXentLoss
from data.augmentations import SimCLRAugmentation


class CIFAR10Contrastive(torch.utils.data.Dataset):
    def __init__(self, root, train=True, download=True, image_size=32):
        self.dataset = torchvision.datasets.CIFAR10(
            root=root, train=train, download=download, transform=None
        )
        self.augmentation = SimCLRAugmentation(image_size=image_size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        view1, view2 = self.augmentation(image)
        return view1, view2, label


def train_simclr(
    epochs=100,
    batch_size=256,
    lr=3e-4,
    temperature=0.5,
    projection_dim=128,
    encoder_dim=512,
    save_every=10,
    device='cuda'
):
    # --- dataset ---
    train_dataset = CIFAR10Contrastive(root='/content/data', train=True, download=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )

    # --- model and loss ---
    model = SimCLR(encoder_dim=encoder_dim, projection_dim=projection_dim).to(device)
    loss_fn = NTXentLoss(temperature=temperature, device=device)

    # --- optimizer and scheduler ---
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0
    )

    # --- logging ---
    loss_history = []
    checkpoint_dir = '/content/drive/MyDrive/Self-Supervised-Learning/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"Training SimCLR for {epochs} epochs on {device}")
    print(f"Batch size: {batch_size} | Temperature: {temperature} | LR: {lr}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)

        for view1, view2, _ in loop:
            view1 = view1.to(device)
            view2 = view2.to(device)

            # forward pass
            z1, z2 = model(view1, view2)

            # compute loss
            loss = loss_fn(z1, z2)

            # backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # step scheduler
        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        print(f"Epoch {epoch:>3}/{epochs} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        # save checkpoint every N epochs
        if epoch % save_every == 0:
            ckpt_path = f"{checkpoint_dir}/simclr_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

    # save final model
    final_path = f"{checkpoint_dir}/simclr_final.pt"
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss_history[-1],
    }, final_path)
    print(f"\nFinal model saved: {final_path}")

    return model, loss_history


def plot_loss(loss_history):
    plt.figure(figsize=(9, 4))
    plt.plot(loss_history, linewidth=2)
    plt.title("SimCLR Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("NT-Xent Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/Self-Supervised-Learning/logs/simclr_loss.png')
    plt.show()
    print("Loss curve saved to logs/")
