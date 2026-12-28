"""Fingerprint the exact files used by a run, before training or evaluation."""
import hashlib
import os
from pathlib import Path


def file_hash(path):
    """SHA-256 of a file's bytes, or None for a missing optional input."""
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_dataset_index(datasets):
    """Reject cross-split path/byte overlap; retain loader order within each split."""
    index, path_owner, content_owner = {}, {}, {}
    for split, dataset in datasets.items():
        if len(dataset.im_files) != len(dataset.label_files):
            raise ValueError(f'{split}: image and label path counts differ')
        rows = index[split] = []
        for image, label in zip(dataset.im_files, dataset.label_files):
            image, label = Path(image).resolve(), Path(label).resolve()
            key = os.path.normcase(str(image))
            other = path_owner.setdefault(key, split)
            if other != split:
                raise ValueError(f'{other}/{split} image paths overlap: {image}')
            digest = file_hash(image)
            if digest is None:
                raise FileNotFoundError(f'{split}: missing image: {image}')
            other, previous = content_owner.setdefault(digest, (split, image))
            if other != split:
                raise ValueError(f'{other}/{split} image bytes overlap: {previous} and {image}')
            rows.append(dict(image=str(image), image_sha256=digest,
                             label=str(label), label_sha256=file_hash(label)))
    return index
