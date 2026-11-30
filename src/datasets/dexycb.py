import os
from io import BytesIO
from pathlib import Path

import cv2
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from constants import IDS_TO_CAMERAS, SUBJECT_IDS
from datasets import utils
from datasets.augment import SampleAugmentor
from datasets.shards import ShardedDataset, read_metadata, selected_views
from models.mano_decoder import ManoDecoder


class DexYCBPreprocessor:
    def __init__(self, config, split, views):
        root = Path(config["dataset_dir"])
        self.views = np.asarray(views)
        self.cameras = [IDS_TO_CAMERAS[view] for view in views]
        self.root_idx = views.index(2) if len(views) == 8 else 0
        self.calib = np.load(root / "calib.npy", allow_pickle=True).item()
        self.sequences = np.load(root / "sequences_meta.npy", allow_pickle=True).item()
        intrinsics = {key.split("_")[0]: value["color"] for key, value in self.calib["intrinsics"].items()}
        self.intrinsics = np.asarray([
            [intrinsics[camera][key] for key in ("fx", "fy", "ppx", "ppy")] for camera in self.cameras
        ])
        self.mano = ManoDecoder(models_dir=config["mano_models_dir"])
        self.augment = split == "train" and config.get("augment", False)
        self.noise_3d = split == "train" and config.get("noise_3d", False)
        self.augmentor = SampleAugmentor()
        self.include_full_rgb = config.get("include_full_rgb", True)
        self.pad_image = config.get("pad_image", True)
        self.mask_invisible = config.get("mask_invisible_joints", True)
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

    def __call__(self, frame_id, sample):
        sequence, frame = frame_id.rsplit(".", 1)
        subject, sequence = sequence.split("-", 1)
        subject = SUBJECT_IDS[subject]
        metadata = self.sequences[os.path.join(subject, sequence)]
        calibration = self.calib["extrinsics"][f"extrinsics_{metadata['extrinsics']}"]
        extrinsics = np.stack([calibration[camera] for camera in self.cameras])
        betas = self.calib["mano_shapes"][f"mano_{metadata['mano_calib'][0]}"]["betas"].astype(np.float32)

        full_rgb, rgb, heatmaps = [], [], []
        joints_img, joints_crop_img, invisible = [], [], []
        joints_cam, vertices, roots, poses = [], [], [], []
        bboxes, cropped_bboxes = [], []
        for view in self.views:
            image = cv2.imdecode(np.frombuffer(sample[f"cam{view}-color"], dtype=np.uint8), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            with np.load(BytesIO(sample[f"cam{view}-labels"])) as labels:
                joints_2d = labels["joint_2d"][0].astype(np.float32)
                joints_3d = labels["joint_3d"][0].astype(np.float32) * 1000
                pose = labels["pose_m"][0].astype(np.float32)

            with torch.no_grad():
                verts, _ = self.mano.decode(torch.from_numpy(pose[None]), torch.from_numpy(betas[None]), side="right")
            if self.noise_3d:
                noisy = joints_3d + 5 + np.random.randn(21, 3) + 5 + np.random.randn(1)
                scale = 1 + 0.01 * (np.random.rand() * 2 - 1)
                joints_3d = (scale * (noisy - noisy[0]) + noisy[0]).astype(np.float32)
            root = joints_3d[:1].copy()

            resolution = image.shape[:2]
            visible = utils.get_visible_joints_2d(joints_2d, resolution)
            bbox = utils.points2d_to_bbox(joints_2d, margin=40, square=True)
            clipped = utils.bbox_to_cropped_bbox(bbox, resolution)
            crop = utils.crop_and_pad_image if self.pad_image else utils.crop_image
            crop_box = bbox if self.pad_image else clipped
            crop_joints = utils.batch_joints_img_to_cropped_joints(
                joints_2d[None], crop_box[None], self.image_size
            )[0]
            if np.any(visible):
                cropped = crop(image, crop_box)
                if self.augment:
                    cropped = self.augmentor(cropped)
            else:
                cropped = np.zeros((10, 10, 3), dtype=np.uint8)

            view_heatmaps = []
            for index in range(21):
                if self.mask_invisible:
                    heatmap = np.zeros(resolution)
                    if visible[index]:
                        heatmap = crop(utils.generate_heatmap(heatmap, joints_2d[index], sigma=3), crop_box)
                else:
                    heatmap = np.zeros((self.image_size, self.image_size))
                    heatmap = utils.generate_heatmap(heatmap, crop_joints[index], sigma=3)
                view_heatmaps.append(self.heatmap(heatmap))

            if self.include_full_rgb:
                full_rgb.append(self.full_image(image))
            rgb.append(self.image(cropped))
            heatmaps.append(torch.cat(view_heatmaps))
            joints_img.append(joints_2d)
            joints_crop_img.append(crop_joints)
            invisible.append(visible == 0)
            joints_cam.append(joints_3d - root)
            vertices.append(verts[0].numpy() - root)
            roots.append(root)
            poses.append(pose)
            bboxes.append(bbox)
            cropped_bboxes.append(clipped)

        root = self.root_idx
        return {
            "selected_views": self.views,
            "sample_id": f"{subject}_{sequence}_{frame}",
            "cam_params": {"intrinsic": self.intrinsics, "extrinsic": extrinsics},
            "data": {
                **({"full_rgb": torch.stack(full_rgb)} if self.include_full_rgb else {}),
                "rgb": torch.stack(rgb),
                "heatmap": torch.stack(heatmaps).float(),
                "joints_crop_img": np.stack(joints_crop_img),
                "joints_img": np.stack(joints_img),
                "joints_img_mask": np.stack(invisible),
                "joints_cam": joints_cam[root],
                "vertices": vertices[root],
                "all_vertices": np.stack(vertices),
                "root_joint": roots[root],
                "all_joints_cam": np.stack(joints_cam),
                "all_root_joints": np.stack(roots),
                "mano_shape": betas,
                "mano_pose": poses[root],
                "bboxes": np.stack(bboxes),
                "cropped_bboxes": np.stack(cropped_bboxes),
                "root_idx": root,
            },
        }


class DexYCBDataModule(L.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.root = Path(config["dataset_dir"])
        self.metadata = read_metadata(self.root)
        self.views = selected_views(config, 8)
        self.datasets = {}

    def _dataloader(self, split):
        if split not in self.datasets:
            shards = [
                ([self.root / split / f"{shard}.cam{view}.tar" for view in self.views], count)
                for shard, count in sorted(self.metadata[split]["samples_per_shard"].items())
            ]
            components = {f"cam{view}-{name}" for view in self.views for name in ("color", "labels")}
            preprocess = DexYCBPreprocessor(self.config, split, self.views)
            self.datasets[split] = ShardedDataset(shards, components, preprocess)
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
