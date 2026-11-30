import pickle
from io import BytesIO
from pathlib import Path

import lightning as L
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.shards import ShardedDataset, read_metadata, selected_views
from datasets.utils import batch_joints_img_to_cropped_joints


CAMERAS = ("840412062035", "840412062037", "840412062038", "840412062076")
INTRINSICS = np.array([
    [619.598, 619.116, 325.345, 245.441],
    [615.850, 615.477, 316.062, 247.156],
    [619.475, 619.189, 313.715, 223.921],
    [615.665, 615.090, 306.514, 240.344],
], dtype=np.float32)
JOINT_ORDER = [0, 17, 18, 19, 20, *range(1, 17)]
HELD_OUT_SHARDS = {"val": {"0009"}, "test": {"0003", "0007"}}


class MVHandPreprocessor:
    def __init__(self, config, split, views):
        self.directory = Path(config["dataset_dir"])
        self.views = np.asarray(views)
        self.root_idx = views.index(3) if 3 in views else 0
        self.calibration = {}
        self.joints = {}
        self.include_full_rgb = config.get("include_full_rgb", True)
        self.image_size = config.get("image_size", 256)
        heatmap_size = config.get("heatmap_size", 32)
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.full_image = transforms.Compose([transforms.ToTensor(), normalize])
        self.image = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((self.image_size, self.image_size), antialias=True),
            normalize,
        ])
        self.heatmap = transforms.Compose([
            transforms.ToTensor(), transforms.Resize((heatmap_size, heatmap_size), antialias=True),
        ])
        self.augment = split == "train" and config.get("augment", False)
        self.augmentor = transforms.Compose([
            transforms.ColorJitter(brightness=.3, contrast=.1, saturation=.1, hue=.1),
            transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 3)),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
            transforms.RandomPosterize(bits=6, p=0.5),
            transforms.RandomAutocontrast(p=0.5),
        ])
        self.sigma = 2
        axis = np.arange(-3 * self.sigma - 1, 3 * self.sigma + 2)
        self.gaussian = np.exp(-(axis**2 + axis[:, None]**2) / (2 * self.sigma**2))

    def _load_sequence(self, sequence):
        if sequence not in self.joints:
            with (self.directory / f"{sequence}_calib.pkl").open("rb") as file:
                calibration = pickle.load(file)
            self.calibration[sequence] = np.stack([calibration[CAMERAS[view]] for view in self.views])
            joints = np.load(self.directory / f"{sequence}_joints.npy")
            self.joints[sequence] = joints.reshape(-1, 21, 4, 1).astype(np.float32)

    def _make_heatmap(self, point, height, width):
        heatmap = np.zeros((height, width), dtype=np.float32)
        if point[0] > 0:
            x, y = map(int, point)
            if 0 <= x < width and 0 <= y < height:
                radius = 3 * self.sigma + 1
                left, top = x - radius, y - radius
                x0, x1 = max(left, 0), min(x + radius + 1, width)
                y0, y1 = max(top, 0), min(y + radius + 1, height)
                heatmap[y0:y1, x0:x1] = self.gaussian[y0-top:y1-top, x0-left:x1-left]
        return heatmap

    def __call__(self, frame_id, sample):
        sequence, index = frame_id.rsplit(".", 1)
        self._load_sequence(sequence)
        intrinsics = INTRINSICS[self.views]
        extrinsics = self.calibration[sequence].copy()
        world_joints = self.joints[sequence][int(index), JOINT_ORDER]
        world_vertices = pickle.loads(sample["mano"])["verts"]

        full_rgb, rgb, heatmaps = [], [], []
        joints_img, joints_cam, vertices, roots, bboxes = [], [], [], [], []
        for index, view in enumerate(self.views):
            with Image.open(BytesIO(sample[f"rgb_cam{view}"])) as frame:
                image = np.array(frame.convert("RGB"))
            height, width = image.shape[:2]
            inverse = np.linalg.inv(extrinsics[index])
            joints_3d = (inverse @ world_joints)[:, :3, 0].astype(np.float32)
            verts = (inverse @ world_vertices)[:, :3, 0].astype(np.float32)
            fx, fy, cx, cy = intrinsics[index]
            joints_2d = joints_3d[:, :2] * [fx, fy] / joints_3d[:, 2:3] + [cx, cy]
            root = joints_3d[:1].copy()

            # The original crops start at zero on the left/top and use a 60-pixel margin.
            left = max(int(min(joints_2d[:, 0])) - 60, 0)
            top = max(int(min(joints_2d[:, 1])) - 60, 0)
            right = int(max(joints_2d[:, 0])) + 60
            bottom = int(max(joints_2d[:, 1])) + 60
            crop = image[top:bottom, left:right].copy()
            if self.augment:
                crop = np.asarray(self.augmentor(Image.fromarray(crop))).copy()

            if self.include_full_rgb:
                full_rgb.append(self.full_image(image))
            rgb.append(self.image(crop))
            heatmaps.append(torch.cat([
                self.heatmap(self._make_heatmap(point, height, width)[top:bottom, left:right].copy())
                for point in joints_2d
            ]))
            joints_img.append(joints_2d)
            joints_cam.append(joints_3d - root)
            vertices.append(verts - root)
            roots.append(root)
            bboxes.append([left, top, right, bottom])

        bboxes = np.asarray(bboxes)
        joints_img = np.stack(joints_img)
        extrinsics[:, :3, 3] /= 1000  # mm to m, as expected by the projection loss
        root = self.root_idx
        return {
            "seq": sequence,
            "sample_id": frame_id,
            "selected_views": self.views,
            "cam_params": {"intrinsic": intrinsics, "extrinsic": extrinsics.astype(np.float32)},
            "data": {
                "rgb": torch.stack(rgb),
                **({"full_rgb": torch.stack(full_rgb)} if self.include_full_rgb else {}),
                "heatmap": torch.stack(heatmaps),
                "vertices": vertices[root],
                "all_vertices": np.stack(vertices),
                "joints_img": joints_img,
                "joints_crop_img": batch_joints_img_to_cropped_joints(joints_img, bboxes, self.image_size),
                "joints_cam": joints_cam[root],
                "all_joints_cam": np.stack(joints_cam),
                "root_joint": roots[root],
                "all_root_joints": np.stack(roots),
                "bboxes": bboxes,
                "root_idx": root,
            },
        }


class MVHandDataModule(L.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.root = Path(config["dataset_dir"])
        self.metadata = read_metadata(self.root)["trainval"]["samples_per_shard"]
        self.views = selected_views(config, 4)
        self.datasets = {}

    def _dataloader(self, split):
        if split not in self.datasets:
            shard_ids = HELD_OUT_SHARDS.get(split)
            if split == "train":
                shard_ids = self.metadata.keys() - HELD_OUT_SHARDS["val"] - HELD_OUT_SHARDS["test"]
            groups = ["mano"] + [f"rgb_cam{view}" for view in self.views]
            shards = [
                ([self.root / f"trainval.{shard}.{group}.tar" for group in groups], self.metadata[shard])
                for shard in sorted(shard_ids)
            ]
            preprocess = MVHandPreprocessor(self.config, split, self.views)
            self.datasets[split] = ShardedDataset(shards, set(groups), preprocess)
        return DataLoader(self.datasets[split], batch_size=self.config["batch_size"],
                          num_workers=self.config["num_workers"], pin_memory=True,
                          shuffle=split == "train", drop_last=split == "train")

    def train_dataloader(self):
        return self._dataloader("train")

    def val_dataloader(self):
        return self._dataloader("val")

    def test_dataloader(self):
        return self._dataloader("test")

    def predict_dataloader(self):
        return self.test_dataloader()
