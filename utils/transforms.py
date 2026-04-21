import albumentations as A
from albumentations.pytorch import ToTensorV2


def train_augment(img):
    train_transform = A.Compose([
        A.Flip(),
        A.ShiftScaleRotate(),
        A.OneOf([
            A.RandomBrightnessContrast(p=1),
            A.RandomGamma(p=1),
        ]),
        A.OneOf([
            A.Sharpen(p=1),
            A.Blur(blur_limit=3, p=1),
            A.Downscale(scale_min=0.7, scale_max=0.9, p=1),
        ]),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)),
        ToTensorV2(),
    ])
    return train_transform(image=img)["image"]


def test_augment(img):
    test_transform = A.Compose([
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)),
        ToTensorV2(),
    ])
    return test_transform(image=img)["image"]
