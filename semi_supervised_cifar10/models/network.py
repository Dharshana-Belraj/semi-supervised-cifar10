"""
network.py — CNN backbone for CIFAR-10 semi-supervised learning.
Uses a ResNet-style architecture with dropout for MC-Dropout uncertainty estimation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Basic residual block with optional downsampling."""

    def __init__(self, in_channels, out_channels, stride=1, dropout_rate=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.drop  = nn.Dropout2d(p=dropout_rate)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class CIFARResNet(nn.Module):
    """
    Lightweight ResNet for CIFAR-10.
    Dropout layers remain active during inference when mc_dropout=True,
    enabling Monte Carlo Dropout uncertainty estimation.
    """

    def __init__(self, num_classes=10, dropout_rate=0.15, lightweight=False):
        super().__init__()
        self.dropout_rate = dropout_rate

        # Lightweight mode: half the channels — ~4x fewer params, much faster on CPU
        ch = [32, 64, 128, 256] if lightweight else [64, 128, 256, 512]

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, ch[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU(inplace=True),
        )

        # Residual stages
        self.stage1 = self._make_stage(ch[0], ch[0], blocks=2, stride=1)
        self.stage2 = self._make_stage(ch[0], ch[1], blocks=2, stride=2)
        self.stage3 = self._make_stage(ch[1], ch[2], blocks=2, stride=2)
        self.stage4 = self._make_stage(ch[2], ch[3], blocks=2, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout_fc = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(ch[3], num_classes)

        self._init_weights()

    def _make_stage(self, in_ch, out_ch, blocks, stride):
        layers = [ResidualBlock(in_ch, out_ch, stride, self.dropout_rate)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_ch, out_ch, 1, self.dropout_rate))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, mc_dropout=False):
        """
        Args:
            x: input tensor [B, 3, 32, 32]
            mc_dropout: if True, keep dropout active (for uncertainty estimation)
        Returns:
            logits [B, num_classes]
        """
        if mc_dropout:
            # Force dropout ON even in eval mode
            def _enable_dropout(module):
                if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                    module.train()
            self.apply(_enable_dropout)

        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.stage4(out)
        out = self.pool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout_fc(out)
        out = self.fc(out)
        return out

    def predict_with_uncertainty(self, x, n_passes=20, device='cpu'):
        """
        Monte Carlo Dropout inference.

        Args:
            x: input tensor [B, 3, 32, 32]
            n_passes: number of stochastic forward passes
            device: torch device

        Returns:
            mean_probs   : [B, num_classes]  — calibrated probability estimates
            uncertainty  : [B]               — predictive entropy (higher = less certain)
            predicted    : [B]               — argmax of mean_probs
        """
        self.eval()
        x = x.to(device)
        all_probs = []

        with torch.no_grad():
            for _ in range(n_passes):
                logits = self.forward(x, mc_dropout=True)
                probs  = F.softmax(logits, dim=-1)
                all_probs.append(probs.unsqueeze(0))

        all_probs   = torch.cat(all_probs, dim=0)          # [n_passes, B, C]
        mean_probs  = all_probs.mean(dim=0)                 # [B, C]

        # Predictive entropy: H[y|x] = -sum p(y|x) log p(y|x)
        eps         = 1e-8
        entropy     = -(mean_probs * (mean_probs + eps).log()).sum(dim=-1)  # [B]
        predicted   = mean_probs.argmax(dim=-1)             # [B]

        return mean_probs, entropy, predicted
