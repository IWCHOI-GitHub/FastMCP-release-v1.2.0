import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class CNN(nn.Module):
    def __init__(self, seq_len, num_classes):
        super(CNN, self).__init__()
        self.feature = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # flatten 차원 계산
        L1 = (seq_len - 4) // 2
        L2 = (L1 - 4) // 2
        flat_dim = L2 * 128

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, num_classes)
        )

    def forward(self, x):
        x = self.feature(x)
        x = self.classifier(x)
        return x


class CNNDeep(nn.Module):
    def __init__(self, seq_len, num_classes):
        super(CNNDeep, self).__init__()
        self.feature = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # flatten 차원 계산: 세 번 풀링 후 길이
        L1 = (seq_len - 4) // 2
        L2 = (L1 - 4) // 2
        L3 = (L2 - 4) // 2
        flat_dim = L3 * 256

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)   # 여기 num_classes 사용
        )

    def forward(self, x):
        x = self.feature(x)
        x = self.classifier(x)
        return x

class ChannelAttentionBlock(nn.Module):
    def __init__(self, channel, r=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(channel, channel // r, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(channel // r, channel, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)           # (B, C)
        y = self.relu(self.fc1(y))                # (B, C//r)
        y = self.sigmoid(self.fc2(y)).view(b, c, 1)  # (B, C, 1)
        return x * y                              # channel-wise scale


class CACNN(nn.Module):
    """
    Channel‐Attention 기반 8-class CNN (Xi'an 연구진 모델)
    input: (B, 1, L) 1D 스펙트럼
    """
    def __init__(self, seq_len, num_classes=8, r=16):
        super().__init__()
        # Conv Block 1
        self.block1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding='same'),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.ca1 = ChannelAttentionBlock(64, r)

        # Conv Block 2
        self.block2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding='same'),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.ca2 = ChannelAttentionBlock(128, r)

        # Conv Block 3
        self.block3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding='same'),
            nn.BatchNorm1d(256), nn.ReLU(),
            # no pooling here
        )
        self.ca3 = ChannelAttentionBlock(256, r)

        # classifier
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # → (B, 256, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),             # → (B, 256)
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.ca1(self.block1(x))
        x = self.ca2(self.block2(x))
        x = self.ca3(self.block3(x))
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


class ConvAutoencoder(nn.Module):
    """
    1D Convolutional Autoencoder with classification head.
    Returns: reconstruction and class logits.
    """
    def __init__(self, seq_len, latent_dim=64, num_classes=8):
        super(ConvAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2)
        )
        L1 = seq_len // 2
        L2 = L1 // 2
        self.flatten_dim = 32 * L2
        # Bottleneck and classifier
        self.fc1 = nn.Linear(self.flatten_dim, latent_dim)
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, num_classes)
        )
        self.fc2 = nn.Linear(latent_dim, self.flatten_dim)
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        # Encode
        enc = self.encoder(x)
        flat = enc.view(enc.size(0), -1)
        z = self.fc1(flat)
        # Classification branch
        logits = self.classifier(z)
        # Decode
        dec_flat = self.fc2(z)
        dec = dec_flat.view(enc.size(0), 32, enc.size(2))
        recon = self.decoder(dec)
        return recon, logits



class UrbanRadiationCNNMLP256(nn.Module):
    def __init__(self, input_dim=256, num_classes=8, hidden_dim=64):
        super().__init__()
        # ── 1D-CNN branch ──
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(32)
        self.pool  = nn.MaxPool1d(2)  # 두 번 풀링 → feature length // 4

        cnn_out_len = input_dim // 4  # 256→64
        cnn_out_dim = cnn_out_len * 32

        self.fc_cnn = nn.Linear(cnn_out_dim, hidden_dim)

        # ── MLP branch ──
        self.fc_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

        # ── Fusion & Classifier ──
        self.fc_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # 입력 차원 맞추기
        if x.dim() == 4:
            x = x.squeeze(2).squeeze(1)
        elif x.dim() == 3:
            x = x.squeeze(1)
        # x: (B, input_dim)

        # CNN branch
        c = x.unsqueeze(1)                             # (B,1,256)
        c = self.pool(F.relu(self.bn1(self.conv1(c)))) # (B,16,128)
        c = self.pool(F.relu(self.bn2(self.conv2(c)))) # (B,32,64)
        c = c.view(c.size(0), -1)                      # (B, 32*64)
        c = F.relu(self.fc_cnn(c))                     # (B, hidden_dim)

        # MLP branch
        m = self.fc_mlp(x)                             # (B, hidden_dim)

        # Fuse & classify
        f   = torch.cat([c, m], dim=1)                 # (B, hidden_dim*2)
        out = self.fc_fuse(f)                          # (B, num_classes)
        return out


# ---------------------------
# ResNet1D-50 (Bottleneck)
# ---------------------------
class Bottleneck1D(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 base_width=64, groups=1, dilation=1):
        super().__init__()
        width = int(planes * (base_width / 64.0)) * groups

        self.conv1 = nn.Conv1d(inplanes, width, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm1d(width)

        self.conv2 = nn.Conv1d(
            width, width, kernel_size=3, stride=stride,
            padding=dilation, dilation=dilation, groups=groups, bias=False
        )
        self.bn2   = nn.BatchNorm1d(width)

        self.conv3 = nn.Conv1d(width, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm1d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class ResNet1D(nn.Module):
    """
    ResNet1D backbone (Bottleneck blocks).

    Args:
        block: residual block class (Bottleneck1D)
        layers: list, number of blocks in each stage (e.g., [3,4,6,3] for ResNet-50)
        in_ch: input channels (default=1 for 1D spectrum)
        num_classes: output classes
    """
    def __init__(self, block, layers, in_ch=1, num_classes=8):
        super().__init__()
        self.inplanes = 64

        # Stem
        self.conv1 = nn.Conv1d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1   = nn.BatchNorm1d(64)
        self.relu  = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Stages
        self.layer1 = self._make_layer(block,  64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Head
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # He init (torchvision style)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Zero‑init last BN in each residual branch
        for m in self.modules():
            if isinstance(m, Bottleneck1D):
                nn.init.zeros_(m.bn3.weight)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        out_channels = planes * block.expansion

        if stride != 1 or self.inplanes != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride=stride, downsample=downsample))
        self.inplanes = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, 1, L)
        x = self.relu(self.bn1(self.conv1(x)))  # -> (B,64,L/2)
        x = self.maxpool(x)                     # -> (B,64,L/4)

        x = self.layer1(x)                      # -> (B,256, ...)
        x = self.layer2(x)                      # -> (B,512, ...)
        x = self.layer3(x)                      # -> (B,1024,...)
        x = self.layer4(x)                      # -> (B,2048,...)

        x = self.avgpool(x)                     # -> (B,2048,1)
        x = torch.flatten(x, 1)                 # -> (B,2048)
        x = self.fc(x)                          # -> (B,num_classes)
        return x

def _standardize_1d_input(x: torch.Tensor) -> torch.Tensor:
    """
    Accepts (B,L), (B,1,L), (B,C,L), (B,L,C) and returns (B,C,L).
    """
    if x.dim() == 2:
        x = x.unsqueeze(1)  # (B,L) -> (B,1,L)
    elif x.dim() == 3:
        # If channels are last (B,L,C) and L > C (usual), permute to (B,C,L)
        if x.shape[1] > x.shape[2]:
            x = x.permute(0, 2, 1)
    else:
        raise ValueError(f"Expect 2D/3D tensor, got {tuple(x.shape)}")
    return x.contiguous()

class ResNet1D50(nn.Module):
    """
    Drop-in wrapper so you can call either:
        ResNet1D50(seq_len, num_classes)   # seq_len은 무시, in_ch=1로 사용
        ResNet1D50(in_ch=1, num_classes=8) # 명시적으로 채널 지정
    Additionally, this wrapper standardizes input to (B,C,L) inside forward.
    """
    def __init__(self, seq_len_or_in_ch=1, num_classes=8, *, in_ch=None, adapt_input=True):
        super().__init__()
        # Heuristic: if user passes a large int (e.g., 256), it's seq_len → use in_ch=1.
        # If user passes small int via positional (1, 2, 3...), treat as in_ch.
        if in_ch is None:
            if isinstance(seq_len_or_in_ch, int) and seq_len_or_in_ch > 16:
                in_ch = 1          # interpret as seq_len
                self.seq_len = seq_len_or_in_ch
            else:
                in_ch = int(seq_len_or_in_ch)  # interpret as in_ch
                self.seq_len = None
        else:
            self.seq_len = None

        self.adapt_input = adapt_input
        self.backbone = ResNet1D(Bottleneck1D, [3, 4, 6, 3], in_ch=in_ch, num_classes=num_classes)

    def forward(self, x):
        if self.adapt_input:
            x = _standardize_1d_input(x)
        return self.backbone(x)

# === replace: factory ===
def resnet1d50(arg=1, num_classes=8, *, in_ch=None, adapt_input=True):
    """
    resnet1d50(seq_len, num_classes)   -> in_ch=1로 생성
    resnet1d50(in_ch=1, num_classes=8) -> 명시적
    """
    return ResNet1D50(arg, num_classes, in_ch=in_ch, adapt_input=adapt_input)
