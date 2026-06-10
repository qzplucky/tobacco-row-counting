import torch
from torch.utils.data import DataLoader
from dataset.learning_dataset import dataset_wrapper

HEIGHT = 1024
WIDTH = 1024
BATCH_SIZE = 2

if __name__ == "__main__":

    DATASET = ['data']
    root = r'C:\\Users\GIV\Project\winproject\DL_vineyard_segmentation_study-main\DL_vineyard_segmentation_study-main\dataset\learning'
    sensor = 'altum'
    bands = {'R': True, 'G': True, 'B': True}

    dataset = dataset_wrapper(
        root,
        DATASET,
        sensor,
        bands,
        agro_index={'NDVI': False},
        transform=None,
        path_type='global',
        fraction=1
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))

    imgs = batch['bands']
    masks = batch['mask']

    print("=== IMAGE INFO ===")
    print("type:", type(imgs))
    print("shape:", imgs.shape)
    print("dtype:", imgs.dtype)
    print("min / max:", imgs.min().item(), imgs.max().item())

    print("\n=== MASK INFO ===")
    print("type:", type(masks))
    print("shape:", masks.shape)
    print("dtype:", masks.dtype)
    print("unique values:", torch.unique(masks))
