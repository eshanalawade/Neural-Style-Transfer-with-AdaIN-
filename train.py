from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from utils.utils import (ImageFolderDataset, get_transform,
                         calc_mean_std, adaptive_instance_normalization)
from utils.models import VGGEncoder, Decoder

Image.MAX_IMAGE_PIXELS = None  # allow very large paintings

# Settings
EPOCHS = 5
BATCH_SIZE = 4
LR = 1e-4
STYLE_WEIGHT = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# 1. Load images
transform = get_transform(512, True, 256)
content = DataLoader(ImageFolderDataset("content_data", transform),
                     batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
style = DataLoader(ImageFolderDataset("style_data", transform),
                   batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# 2. Create the models
encoder = VGGEncoder("vgg_normalised.pth").to(device).eval()
decoder = Decoder().to(device)
optimizer = torch.optim.Adam(decoder.parameters(), lr=LR)
mse = torch.nn.MSELoss()

save_dir = Path("experiment")
save_dir.mkdir(exist_ok=True)

# 3. Train
for epoch in range(EPOCHS):
    bar = tqdm(zip(content, style), total=min(len(content), len(style)))
    for c, s in bar:
        c, s = c.to(device), s.to(device)

        c_feats = encoder(c)
        s_feats = encoder(s)
        t = adaptive_instance_normalization(c_feats[-1], s_feats[-1])
        output = decoder(t)
        o_feats = encoder(output)

        content_loss = mse(o_feats[-1], t)
        style_loss = 0
        for o, st in zip(o_feats, s_feats):
            o_mean, o_std = calc_mean_std(o)
            s_mean, s_std = calc_mean_std(st)
            style_loss += mse(o_mean, s_mean) + mse(o_std, s_std)

        loss = content_loss + STYLE_WEIGHT * style_loss

        optimizer.zero_grad()  # clear old corrections
        loss.backward()        # find new corrections
        optimizer.step()       # update the decoder

        bar.set_description(f"Epoch {epoch+1} loss {loss.item():.2f}")

    # 4. Save the model and a sample
    torch.save(decoder.state_dict(), save_dir / "decoder_final.pth")
    save_image(torch.cat([c, s, output]), save_dir / "sample.png",
               nrow=BATCH_SIZE)