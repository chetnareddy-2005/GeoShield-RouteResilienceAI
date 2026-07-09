import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """
    Attention Gate from Attention U-Net paper
    """

    def __init__(self, F_g, F_l, F_int):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):

        g1 = self.W_g(g)
        x1 = self.W_x(x)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi
    
class AttentionUNet(nn.Module):

        def __init__(self):
            super().__init__()

            # Encoder
            self.down1 = DoubleConv(3, 64)
            self.pool1 = nn.MaxPool2d(2)

            self.down2 = DoubleConv(64, 128)
            self.pool2 = nn.MaxPool2d(2)

            # Bottleneck
            self.middle = DoubleConv(128, 256)

            # Decoder
            self.up1 = nn.ConvTranspose2d(256, 128, 2, 2)
            self.att1 = AttentionGate(
                F_g=128,
                F_l=128,
                F_int=64
            )
            self.conv1 = DoubleConv(256, 128)

            self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
            self.att2 = AttentionGate(
                F_g=64,
                F_l=64,
                F_int=32
            )
            self.conv2 = DoubleConv(128, 64)

            self.final = nn.Conv2d(64, 1, 1)

        def forward(self, x):

            # Encoder
            d1 = self.down1(x)
            p1 = self.pool1(d1)

            d2 = self.down2(p1)
            p2 = self.pool2(d2)

            # Bottleneck
            m = self.middle(p2)

            # Decoder 1
            u1 = self.up1(m)

            d2 = self.att1(
                g=u1,
                x=d2
            )

            u1 = torch.cat(
                [u1, d2],
                dim=1
            )

            u1 = self.conv1(u1)

            # Decoder 2
            u2 = self.up2(u1)

            d1 = self.att2(
                g=u2,
                x=d1
            )

            u2 = torch.cat(
                [u2, d1],
                dim=1
            )

            u2 = self.conv2(u2)

            return torch.sigmoid(
                self.final(u2)
            )