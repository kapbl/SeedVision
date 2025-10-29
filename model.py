import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 3D-ResNet 残差块
# ============================================================
class BasicBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(identity)
        return F.relu(out)

# ============================================================
# 3D-ResNet 骨干
# ============================================================
class ResNet3DEncoder(nn.Module):
    def __init__(self, in_channels=1, layers=[2, 2, 2, 2], base_channels=32):
        super().__init__()

        self.conv1 = nn.Conv3d(in_channels, base_channels, kernel_size=7, stride=(2,2,2), padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(base_channels, base_channels, layers[0])
        self.layer2 = self._make_layer(base_channels, base_channels*2, layers[1], stride=2)
        self.layer3 = self._make_layer(base_channels*2, base_channels*4, layers[2], stride=2)
        self.layer4 = self._make_layer(base_channels*4, base_channels*8, layers[3], stride=2)

        self.global_pool = nn.AdaptiveAvgPool3d((1,1,1))
        self.fc = nn.Linear(base_channels*8, 128)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride=1):
        layers = [BasicBlock3D(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock3D(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, 1, bands, H, W)
        # [2,512,64,64]
        x = x.unsqueeze(1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)  # 输出128维特征向量

# ============================================================
# RGB Encoder (轻量2D CNN)
# ============================================================
class RGBEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc = nn.Linear(128, 64)

    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ============================================================
# SpectralCNN 用于提取光谱
# ============================================================
class SpectralCNN(nn.Module):
    #[batch_size, bands]
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, 5, padding=2) # 卷一下提取相邻波段之间提取局部光谱变化模式
        self.conv2 = nn.Conv1d(32, 64, 5, padding=2) # 再卷一下：Conv2 在 Conv1 的基础上，学习更复杂的光谱组合关系。
        self.pool = nn.AdaptiveAvgPool1d(16)
        self.fc = nn.Linear(64*16, 128)
    def forward(self, x):
        x = x.unsqueeze(1)  # (batch, 1, bands)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        return self.fc(x)

# ============================================================
# Fusion Regressor (3D-ResNet + RGB)
# ============================================================
class FusionResNet3D(nn.Module):
    def __init__(self):
        super().__init__()
        # self.hsi_encoder = ResNet3DEncoder(in_channels=1)
        self.hsi_encoder = SpectralCNN()
        self.rgb_encoder = RGBEncoder()
        self.regressor = nn.Sequential(
            nn.Linear(128 + 64, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, hsi, rgb):
        # 对hsi进行编码 [2,128]
        # h_feat = self.hsi_encoder(hsi)
        # 新的编码器
        # hsi [batch, 512] -> [batch, 128]
        h_feat = self.hsi_encoder(hsi)
        # 对rgb进行编码 [2, 64] - [batch, 64]
        r_feat = self.rgb_encoder(rgb)
        # ->[2, 192]
        x = torch.cat([h_feat, r_feat], dim=1)
        return self.regressor(x)
