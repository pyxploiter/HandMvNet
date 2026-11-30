import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from datasets.shards import ShardedDataset, selected_views


def write_tar(path, names):
    with tarfile.open(path, "w") as archive:
        for name in names:
            content = name.encode()
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))


class ShardedDatasetTest(unittest.TestCase):
    def test_joins_by_frame_id_when_camera_members_are_in_different_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            camera = Path(directory) / "rgb.tar"
            labels = Path(directory) / "labels.tar"
            write_tar(camera, ["sequence.00000.rgb.jpg", "sequence.00001.rgb.jpg"])
            write_tar(labels, ["sequence.00001.pose.npz", "sequence.00000.pose.npz"])
            dataset = ShardedDataset(
                [([camera, labels], 2)], {"rgb", "pose"}, lambda key, sample: (key, sample),
            )
            self.assertEqual(len(dataset), 2)
            key, sample = dataset[1]
            self.assertEqual(key, "sequence.00001")
            self.assertEqual(sample, {"rgb": b"sequence.00001.rgb.jpg", "pose": b"sequence.00001.pose.npz"})

    def test_reports_missing_components_and_incomplete_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.tar"
            write_tar(path, ["sequence.00000.rgb.jpg"])
            with self.assertRaisesRegex(ValueError, "Missing.*pose.*sequence.00000"):
                ShardedDataset([([path], 1)], {"rgb", "pose"}, None)
            with self.assertRaisesRegex(ValueError, "Expected 2 frames.*found 1"):
                ShardedDataset([([path], 2)], {"rgb"}, None)

    def test_view_order_is_preserved_and_duplicate_views_are_rejected(self):
        self.assertEqual(selected_views({"selected_views": [3, 0]}, 4), [3, 0])
        with self.assertRaisesRegex(ValueError, "distinct camera indices"):
            selected_views({"selected_views": [3, 3]}, 4)
