"""anomalib 0.7 collate_fn (without the bounding-box branch, which KolektorSDD2 does not use)."""
from torch.utils.data.dataloader import default_collate


def collate_fn(batch):
    elem = batch[0]
    if isinstance(elem, dict):
        return {key: default_collate([item[key] for item in batch]) for key in elem}
    return default_collate(batch)
