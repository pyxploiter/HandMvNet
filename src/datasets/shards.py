import json
import os
import tarfile
from collections import OrderedDict
from pathlib import Path

from torch.utils.data import Dataset


def read_metadata(root):
    with (Path(root) / "metadata.json").open() as file:
        return json.load(file)


def selected_views(config, count):
    views = list(config.get("selected_views", range(count)))
    if not views or len(set(views)) != len(views) or any(view not in range(count) for view in views):
        raise ValueError(f"Expected distinct camera indices in [0, {count - 1}], got {views}")
    return views


class ShardedDataset(Dataset):
    """Index the required members of uncompressed tar shards by frame ID."""

    def __init__(self, shards, components, preprocess):
        self.components = components
        self.preprocess = preprocess
        self.samples = []
        self.files = OrderedDict()
        self.pid = os.getpid()
        for paths, count in shards:
            frames = {}
            for path in paths:
                with tarfile.open(path, "r:") as tar:
                    for member in tar:
                        parts = Path(member.name).name.rsplit(".", 2)
                        if not member.isfile() or len(parts) != 3:
                            continue
                        frame_id, component, _ = parts
                        if component not in components:
                            continue
                        frame = frames.setdefault(frame_id, {})
                        if component in frame:
                            raise ValueError(f"Duplicate component {component} for {frame_id} in {path}")
                        frame[component] = (path, member.offset_data, member.size)
            if len(frames) != count:
                raise ValueError(f"Expected {count} frames in {paths[0]}, found {len(frames)}")
            for frame_id, frame in frames.items():
                missing = components.difference(frame)
                if missing:
                    raise ValueError(f"Missing {sorted(missing)} for {frame_id} in {paths[0]}")
                self.samples.append((frame_id, frame))

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        return dict(self.__dict__, files=OrderedDict())

    def close(self):
        for archive in self.files.values():
            archive.close()
        self.files.clear()

    def __del__(self):
        self.close()

    def __getitem__(self, index):
        # Keep independent file handles in each DataLoader worker.
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        frame_id, frame = self.samples[index]
        sample = {}
        for component, (path, offset, size) in frame.items():
            archive = self.files.pop(path, None)
            if archive is None:
                archive = path.open("rb", buffering=0)
            self.files[path] = archive
            if len(self.files) > 32:
                self.files.popitem(last=False)[1].close()
            sample[component] = os.pread(archive.fileno(), size, offset)
            if len(sample[component]) != size:
                raise OSError(f"Short read for {frame_id}.{component} in {path}")
        return self.preprocess(frame_id, sample)
