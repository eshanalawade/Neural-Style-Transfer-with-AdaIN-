import torch
import torch.nn as nn


# One block: mirror the border, find patterns, keep positive values
def block(in_ch, out_ch):
    return [nn.ReflectionPad2d(1), nn.Conv2d(in_ch, out_ch, 3), nn.ReLU()]


# Shrinks the image to half
def pool():
    return nn.MaxPool2d(2, 2, ceil_mode=True)


class VGGEncoder(nn.Module):
    def __init__(self, vgg_path):
        super().__init__()
        vgg = nn.Sequential(
            nn.Conv2d(3, 3, 1),
            *block(3, 64), *block(64, 64), pool(),
            *block(64, 128), *block(128, 128), pool(),
            *block(128, 256), *block(256, 256),
            *block(256, 256), *block(256, 256), pool(),
            *block(256, 512),
        )
        # Load the pretrained weights (only the layers we use)
        weights = torch.load(vgg_path, map_location='cpu')
        vgg.load_state_dict({k: weights[k] for k in vgg.state_dict()})

        self.enc_1 = vgg[:4]     # up to relu1_1
        self.enc_2 = vgg[4:11]   # up to relu2_1
        self.enc_3 = vgg[11:18]  # up to relu3_1
        self.enc_4 = vgg[18:31]  # up to relu4_1

        for p in self.parameters():
            p.requires_grad = False  # freeze: don't train

    def forward(self, x, is_test=False):
        h1 = self.enc_1(x)
        h2 = self.enc_2(h1)
        h3 = self.enc_3(h2)
        h4 = self.enc_4(h3)
        if is_test:
            return h4
        return h1, h2, h3, h4


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            *block(512, 256), nn.Upsample(scale_factor=2),
            *block(256, 256), *block(256, 256), *block(256, 256),
            *block(256, 128), nn.Upsample(scale_factor=2),
            *block(128, 128), *block(128, 64), nn.Upsample(scale_factor=2),
            *block(64, 64), *block(64, 3)[:-1],  # no ReLU at the end
        )

    def forward(self, x):
        return self.net(x)