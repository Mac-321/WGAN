# -*- coding: utf-8 -*-
"""
WGAN-GP on MNIST (Gulrajani et al., 2017, "Improved Training of Wasserstein GANs").

Rewritten from the original MLP version (kept as WGAN-GP_original.py). Fixes:
  * Gradient penalty now uses the gradient of the critic w.r.t. x_hat
    (torch.autograd.grad), per sample, instead of (D(x_hat) - 1)^2.
  * No stray backward() on D(x_hat) polluting the critic's gradients.
  * Trains over the whole dataset each epoch (the old `return` sat inside
    the batch loop, so each "epoch" was a single generator step).
  * Real images normalised to [-1, 1] to match the generator's Tanh.
  * Fake images detached during critic updates; fresh real batch per critic step.
  * DCGAN-style convolutional generator / critic (no BatchNorm in the critic).
  * Batch size not hard-coded; uses the GPU if available.

Usage:
    python WGAN-GP.py                    # train from scratch (20 epochs)
    python WGAN-GP.py --epochs 50 --resume
    python WGAN-GP.py --sample           # just show samples from the checkpoint
"""
import argparse
import os

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

Z_DIM = 100
CHECKPOINT = "wgan_gp_mnist.pth"   # new name so older .pth files are not overwritten
SAMPLE_DIR = "samples"


class Generator(nn.Module):
    """z (B, 100) -> image (B, 1, 28, 28) in [-1, 1]."""

    def __init__(self, z_dim=Z_DIM, ch=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, ch * 7 * 7),
            nn.BatchNorm1d(ch * 7 * 7),
            nn.ReLU(True),
        )
        self.net = nn.Sequential(
            nn.ConvTranspose2d(ch, ch // 2, 4, 2, 1),   # 7 -> 14
            nn.BatchNorm2d(ch // 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch // 2, 1, 4, 2, 1),    # 14 -> 28
            nn.Tanh(),
        )
        self.ch = ch

    def forward(self, z):
        x = self.fc(z).view(-1, self.ch, 7, 7)
        return self.net(x)


class Critic(nn.Module):
    """image (B, 1, 28, 28) -> unbounded score (B, 1).

    No BatchNorm: the gradient penalty is computed per sample, and BatchNorm
    mixes samples within a batch, which invalidates it.
    """

    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1),          # 28 -> 14
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch, ch * 2, 4, 2, 1),     # 14 -> 7
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch * 2, ch * 4, 3, 2, 1), # 7 -> 4
            nn.LeakyReLU(0.2, True),
            nn.Flatten(),
            nn.Linear(ch * 4 * 4 * 4, 1),
        )

    def forward(self, x):
        return self.net(x)


def gradient_penalty(critic, real, fake):
    """lambda-free GP term: E[(||grad_x_hat D(x_hat)||_2 - 1)^2]."""
    eps = torch.rand(real.size(0), 1, 1, 1, device=real.device)
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    d_hat = critic(x_hat)
    grads = torch.autograd.grad(
        outputs=d_hat,
        inputs=x_hat,
        grad_outputs=torch.ones_like(d_hat),
        create_graph=True,   # so the penalty itself can be backpropagated
    )[0]
    grad_norm = grads.view(grads.size(0), -1).norm(2, dim=1)
    return ((grad_norm - 1) ** 2).mean()


def train_one_epoch(dataloader, generator, critic, optim_g, optim_d, device,
                    n_critic=5, lam=10.0, max_batches=None):
    """One pass over the data. Every batch is a critic step (fresh real data each
    time, as in the paper); every n_critic-th batch is followed by a generator step."""
    generator.train()
    critic.train()
    loss_g = torch.tensor(0.0)
    for i, (real, _) in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        real = real.to(device)
        b = real.size(0)

        # ---- critic step ----
        z = torch.randn(b, Z_DIM, device=device)
        with torch.no_grad():
            fake = generator(z)
        d_real = critic(real).mean()
        d_fake = critic(fake).mean()
        gp = gradient_penalty(critic, real, fake)
        loss_d = d_fake - d_real + lam * gp
        optim_d.zero_grad(set_to_none=True)
        loss_d.backward()
        optim_d.step()

        # ---- generator step ----
        if (i + 1) % n_critic == 0:
            z = torch.randn(b, Z_DIM, device=device)
            loss_g = -critic(generator(z)).mean()
            optim_g.zero_grad(set_to_none=True)
            loss_g.backward()
            optim_g.step()

        if i % 200 == 0:
            # d_real - d_fake estimates the Wasserstein distance; it should
            # shrink (noisily) as training goes on.
            print(f"  batch {i:4d}  W-est {(d_real - d_fake).item():7.4f}  "
                  f"GP {gp.item():.4f}  lossD {loss_d.item():8.4f}  "
                  f"lossG {loss_g.item():8.4f}")
    return loss_g.item(), loss_d.item()


def save_checkpoint(path, epoch, generator, critic, optim_g, optim_d):
    torch.save({
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": critic.state_dict(),
        "gen_state_dict": optim_g.state_dict(),
        "dis_state_dict": optim_d.state_dict(),
    }, path)


@torch.no_grad()
def save_samples(generator, fixed_z, path):
    generator.eval()
    imgs = generator(fixed_z) * 0.5 + 0.5   # back from [-1, 1] to [0, 1]
    save_image(imgs, path, nrow=8)
    generator.train()


@torch.no_grad()
def show_samples(generator, device, n=64):
    generator.eval()
    imgs = generator(torch.randn(n, Z_DIM, device=device)) * 0.5 + 0.5
    grid = make_grid(imgs.cpu(), nrow=8).permute(1, 2, 0)
    plt.imshow(grid, cmap="gray")
    plt.axis("off")
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n-critic", type=int, default=5)
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--resume", action="store_true", help=f"continue from {CHECKPOINT}")
    p.add_argument("--sample", action="store_true", help="only show samples from the checkpoint")
    p.add_argument("--max-batches", type=int, default=None, help="debug: limit batches per epoch")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    generator = Generator().to(device)
    critic = Critic().to(device)
    # Adam with beta1 = 0 and lr = 1e-4, as in the WGAN-GP paper.
    optim_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.0, 0.9))
    optim_d = torch.optim.Adam(critic.parameters(), lr=args.lr, betas=(0.0, 0.9))

    start_epoch = 0
    if args.resume or args.sample:
        ckpt = torch.load(CHECKPOINT, map_location=device)
        generator.load_state_dict(ckpt["generator_state_dict"])
        critic.load_state_dict(ckpt["discriminator_state_dict"])
        optim_g.load_state_dict(ckpt["gen_state_dict"])
        optim_d.load_state_dict(ckpt["dis_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        print(f"Loaded {CHECKPOINT} (epoch {start_epoch})")

    if args.sample:
        show_samples(generator, device)
        return

    # Normalise to [-1, 1] so real images live in the same range as Tanh output.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    mnist_train = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    train_loader = DataLoader(mnist_train, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=0)

    os.makedirs(SAMPLE_DIR, exist_ok=True)
    fixed_z = torch.randn(64, Z_DIM, device=device)  # same noise each epoch to watch progress

    for epoch in range(start_epoch, start_epoch + args.epochs):
        print(f"Epoch {epoch + 1}/{start_epoch + args.epochs}")
        loss_g, loss_d = train_one_epoch(train_loader, generator, critic, optim_g, optim_d,
                                         device, args.n_critic, args.lam, args.max_batches)
        print(f"  end of epoch: lossG {loss_g:.4f}  lossD {loss_d:.4f}")
        save_samples(generator, fixed_z, os.path.join(SAMPLE_DIR, f"epoch_{epoch + 1:03d}.png"))
        save_checkpoint(CHECKPOINT, epoch + 1, generator, critic, optim_g, optim_d)

    n_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    print(f"Generator parameters: {n_params:,}")


if __name__ == "__main__":
    main()
