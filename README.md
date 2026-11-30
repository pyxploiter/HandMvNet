<p align="center">

  <h1 align="center">HandMvNet: Real-Time 3D Hand Pose Estimation using Multi-View Cross-Attention Fusion</h1>
  <p align="center">
    <a><strong>Muhammad Asad Ali</strong></a>
    ·
    <a><strong>Nadia Robertini</strong></a>
    ·
    <a><strong>Didier Stricker</strong></a>
    
  </p>
  <div align="center">
    <img src="./docs/handmvnet.png" alt="Logo" width="100%">
  </div>

  <p align="center">
    <div align="center">
  
  [![Project Page](https://img.shields.io/badge/Project-Page-blue?style=flat&logo=googlechrome&logoColor=white)](https://pyxploiter.github.io/publications/handmvnet/)
  [![Paper](https://img.shields.io/badge/Paper-arXiv-red?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2608.20093)
  [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FFD21E)](https://huggingface.co/papers/2608.20093)
  [![Demo](https://img.shields.io/badge/Demo-Video-orange?style=flat&logo=gradio&logoColor=white)](https://www.youtube.com/watch?v=hbhqZ3oHohQ)
    </div>
  </p>
</p>

In this work, we present HandMvNet, one of the first real-time method designed to estimate 3D hand motion and shape from multi-view camera images. Unlike previous monocular approaches, which suffer from scale-depth ambiguities, our method ensures consistent and accurate absolute hand poses and shapes. This is achieved through a multi-view attention-fusion mechanism that effectively integrates features from multiple viewpoints. In contrast to previous multi-view methods, our approach eliminates the need for camera parameters as input to learn 3D geometry. HandMvNet also achieves a substantial reduction in inference time while delivering competitive results compared to the state-of-the-art methods, making it suitable for real-time applications. Evaluated on publicly available datasets, HandMvNet qualitatively and quantitatively outperforms previous methods under identical settings.
<br/><br/>

# Dependencies
- Cuda 11.7
- Python 3.8
- Pytorch 2.0.1
- Lightning 2.0.6

## Local setup on Linux

From the repository root, create an isolated Python 3.8 environment with `uv` and install the CUDA 11.7 builds of PyTorch and torchvision first.

```bash
uv venv --python 3.8 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu117 'torch==2.0.1+cu117' 'torchvision==0.15.2+cu117'
uv pip install 'pip<25.1' 'setuptools<76' wheel
uv pip install --no-build-isolation-package chumpy -r requirements.txt
uv pip check
```

Mesh evaluation and the FPS script need `src/mano/MANO_RIGHT.pkl`. The DexYCB loader also needs `src/mano/MANO_LEFT.pkl` when it initializes the MANO decoder. Evaluation needs a compatible HandMvNet checkpoint supplied via `--checkpoint`. [MANO downloads](https://mano.is.tue.mpg.de/download.php)

Set `TORCH_HOME` to use a cache inside the repository. To select a specific GPU, set `CUDA_VISIBLE_DEVICES` before running the commands below.

```bash
export TORCH_HOME="$PWD/env/torch"
```

## Downloads

- [DexYCB-MV processed dataset](https://huggingface.co/datasets/pyxploiter/HandMvNet-DexYCB-MV) → `data/dexycb/`
- [MVHand processed dataset](https://huggingface.co/datasets/pyxploiter/HandMvNet-MVHand) → `data/mvhand/`
- [HandMvNet model and evaluation results](https://huggingface.co/pyxploiter/HandMvNet)

The released checkpoints contain inference state dictionaries. Download the MANO model files separately using the link above. The checkpoints correspond to the ResNet-50 HandMvNet rows in [Table 1](https://arxiv.org/pdf/2608.20093#page=4).

| Dataset | Table 1 row | Checkpoint |
| --- | ---: | --- |
| DexYCB-MV | 6 | [Epoch 150, step 60702](https://huggingface.co/pyxploiter/HandMvNet/resolve/main/dexycb/checkpoints/epoch%3D150-step%3D60702-val_mpjpe%3D5.974.ckpt) |
| HO3D-MV | 14 | [Epoch 80, step 11502](https://huggingface.co/pyxploiter/HandMvNet/resolve/main/ho3d/checkpoints/epoch%3D80-step%3D11502-val_mpjpe%3D2.754.ckpt) |
| MVHand | 19 | [Epoch 94, step 22800](https://huggingface.co/pyxploiter/HandMvNet/resolve/main/mvhand/checkpoints/epoch%3D94-step%3D22800-val_mpjpe%3D2.049.ckpt) |

The released DexYCB-MV split has 4,737 test frames. The paper lists 4,951 DexYCB-MV test frames.

# Datasets

Each release config sets `data.dataset_dir`. Set it to your dataset export directory if you keep the archives elsewhere. Leave the tar files intact and use annotation files from a trusted dataset distribution.

| Dataset | Default path | Expected files |
| --- | --- | --- |
| DexYCB-MV | `data/dexycb` | The `s0_poem` multiview export with `metadata.json`, `calib.npy`, `sequences_meta.npy`, and per-camera tars such as `test/0000.cam0.tar` under `train/`, `val/`, and `test/`. |
| MVHand | `data/mvhand` | The `td/RandomSplit` export with `metadata.json`, the sequence `*_calib.pkl` and `*_joints.npy` files, and `trainval.<shard>.mano.tar` plus `trainval.<shard>.rgb_cam<n>.tar`. |
| HO3D-MV | `data/ho3d` | The `HO3D_mv_train-*.tar` and `HO3D_mv_test-*.tar` archives from the POEM-v2 `HO3D_mv` and `HO3D_mv_test` directories, placed together in the same directory. |

DexYCB uses the split memberships recorded in its metadata. MVHand uses shard `0009` for validation, `0003` and `0007` for test, and the remaining shards for training. Raw downloads need to be prepared in the layouts above. [DexYCB](https://dex-ycb.github.io/), [MVHand](https://github.com/ShichengChen/multiviewDataset), [POEM-v2 archives](https://huggingface.co/datasets/JubSteven/POEM-v2/tree/main)

# Training:
```
python src/train.py --config configs/release/HO3D_HandMvNet.yaml
```
# Evaluation:
#### Test the model
```
python src/eval.py --config configs/release/HO3D_HandMvNet.yaml --checkpoint /path/to/checkpoint.ckpt
```
Use `DexYCB_HandMvNet.yaml` or `MVHand_HandMvNet.yaml` in the same commands for those datasets. Evaluation writes `val.json` and `test.json` to the checkpoint's run directory. Set `eval_output_dir` in the config to write them elsewhere.

#### Inference speed
```
python src/eval_fps.py --config configs/release/HO3D_HandMvNet.yaml
```

# Citation
If you find our work useful in your research, please consider citing:
```
@inproceedings{Ali2025,
  author    = {Ali, Muhammad Asad and Robertini, Nadia and Stricker, Didier},
  title     = {HandMvNet: Real-Time 3D Hand Pose Estimation Using Multi-View Cross-Attention Fusion},
  booktitle = {Proceedings of the 20th International Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications - Volume 2: VISAPP},
  year      = {2025},
  pages     = {555--562},
  isbn      = {978-989-758-728-3},
  issn      = {2184-4321},
  doi       = {10.5220/0013107300003912}
}
```
# Acknowledgement
The following repositories are used in HandMvNet, either in close to original form or as an inspiration:
- [Hand4Whole_RELEASE](https://github.com/mks0601/Hand4Whole_RELEASE)
- [hamer](https://github.com/geopavlakos/hamer)
- [GraFormer](https://github.com/Graformer/GraFormer)
- [POEM](https://github.com/lixiny/POEM)
- [POEM-v2](https://github.com/JubSteven/POEM-v2)
