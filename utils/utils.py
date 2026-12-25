import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# 1. Image loader
class ImageFolderDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.files = [f for f in os.listdir(root)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.files[idx])
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image


# 2. Image resizing
def get_transform(size, crop, final_size):
    steps = []
    if size > 0:
        steps.append(transforms.Resize(size))
    if crop:
        steps.append(transforms.RandomCrop(final_size))
    else:
        steps.append(transforms.Resize(final_size))
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)


# 3. AdaIN
def calc_mean_std(feat, eps=1e-5):
    b, c = feat.size()[:2]
    flat = feat.view(b, c, -1)
    mean = flat.mean(dim=2).view(b, c, 1, 1)
    std = (flat.var(dim=2, unbiased=False) + eps).sqrt().view(b, c, 1, 1)
    return mean, std


def adaptive_instance_normalization(content_feat, style_feat):
    c_mean, c_std = calc_mean_std(content_feat)
    s_mean, s_std = calc_mean_std(style_feat)
    return (content_feat - c_mean) / c_std * s_std + s_mean