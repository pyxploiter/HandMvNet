<h1 align="center">HandMvNet</h1>

<p align="center">
  <strong>Real-Time 3D Hand Pose Estimation Using Multi-View Cross-Attention Fusion</strong><br>
  Muhammad Asad Ali · Nadia Robertini · Didier Stricker
</p>

<p align="center">
  <a href="https://pyxploiter.github.io/publications/handmvnet/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-blue"></a>
  <a href="https://arxiv.org/abs/2608.20093"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv-b31b1b"></a>
  <a href="https://huggingface.co/pyxploiter/HandMvNet"><img alt="Checkpoints on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E"></a>
  <a href="https://www.youtube.com/watch?v=hbhqZ3oHohQ"><img alt="Demo video" src="https://img.shields.io/badge/Demo-Video-orange"></a>
</p>

![HandMvNet architecture](docs/handmvnet.png)

HandMvNet estimates 3D hand joints and reconstructs hand meshes from synchronized RGB camera views. Its cross-attention module fuses information across views. The release includes the base ResNet-50 checkpoints and processed datasets for DexYCB-MV and MVHand. The repository also provides configurations for HRNet and variants that omit camera parameters.

[Setup](#setup) · [Datasets](#datasets) · [Checkpoints](#checkpoints) · [Evaluation](#evaluation) · [Training](#training) · [Citation](#citation)

## Setup

The verified Linux environment uses Python 3.8, PyTorch 2.0.1, torchvision 0.15.2, CUDA 11.7, and Lightning 2.0.6. Run the commands below from the repository root with Git and `uv` installed.

```bash
uv venv --python 3.8 .venv
source .venv/bin/activate

uv pip install --index https://download.pytorch.org/whl/cu117 \
  'torch==2.0.1+cu117' 'torchvision==0.15.2+cu117'
uv pip install 'pip<25.1' 'setuptools<76' wheel
uv pip install --no-build-isolation-package chumpy -r requirements.txt
uv pip check
```

To keep downloaded PyTorch assets in the checkout, run `export TORCH_HOME="$PWD/env/torch"` before running the model.

Download the MANO assets separately. Place `MANO_RIGHT.pkl` in `src/mano/` for mesh evaluation and the inference speed benchmark. Place `MANO_LEFT.pkl` in the same directory when using the DexYCB-MV loader. The configs use `data.mano_models_dir` to locate these files. [MANO downloads](https://mano.is.tue.mpg.de/download.php)

The dataset and checkpoint commands use the Hugging Face CLI. If `hf` is unavailable, install it in a separate tool environment. [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

```bash
uv tool install --python 3.11 huggingface_hub
```

## Datasets

Download the processed datasets you want to use. The Hugging Face downloads follow the layout expected by the loaders.

```bash
hf download pyxploiter/HandMvNet-DexYCB-MV --repo-type dataset --local-dir data/dexycb
hf download pyxploiter/HandMvNet-MVHand --repo-type dataset --local-dir data/mvhand
```

| Dataset | Default path | Expected layout |
| --- | --- | --- |
| [DexYCB-MV](https://huggingface.co/datasets/pyxploiter/HandMvNet-DexYCB-MV) | `data/dexycb/` | `metadata.json`, `calib.npy`, `sequences_meta.npy`, and per-camera archives in `train/`, `val/`, and `test/`. |
| [MVHand](https://huggingface.co/datasets/pyxploiter/HandMvNet-MVHand) | `data/mvhand/` | `metadata.json`, sequence calibration and joint files, and paired `trainval.<shard>.mano.tar` and `trainval.<shard>.rgb_cam<n>.tar` archives. |
| [HO3D-MV](https://huggingface.co/datasets/JubSteven/POEM-v2/tree/main) | `data/ho3d/` | Put the `HO3D_mv_train-*.tar` and `HO3D_mv_test-*.tar` archives from POEM-v2’s `HO3D_mv/` and `HO3D_mv_test/` folders together in this directory. |

Leave the tar files packed and use annotation files from a trusted distribution. If you store a dataset elsewhere, set `data.dataset_dir` in the config. DexYCB-MV uses the split metadata in the release. MVHand uses shard `0009` for validation, shards `0003` and `0007` for test, and the remaining shards for training.

## Checkpoints

The model repository contains three base ResNet-50 inference checkpoints, replay configs, and the corresponding evaluation results. Download the release to `weights/` to preserve the paths used in the evaluation example. [HandMvNet on Hugging Face](https://huggingface.co/pyxploiter/HandMvNet)

```bash
hf download pyxploiter/HandMvNet --local-dir weights
```

| Dataset | Paper row | Checkpoint |
| --- | ---: | --- |
| DexYCB-MV | 6 | [Epoch 150, step 60702](https://huggingface.co/pyxploiter/HandMvNet/resolve/main/dexycb/checkpoints/epoch%3D150-step%3D60702-val_mpjpe%3D5.974.ckpt) |
| HO3D-MV | 14 | [Epoch 80, step 11502](https://huggingface.co/pyxploiter/HandMvNet/resolve/main/ho3d/checkpoints/epoch%3D80-step%3D11502-val_mpjpe%3D2.754.ckpt) |
| MVHand | 19 | [Epoch 94, step 22800](https://huggingface.co/pyxploiter/HandMvNet/resolve/main/mvhand/checkpoints/epoch%3D94-step%3D22800-val_mpjpe%3D2.049.ckpt) |

The checkpoints contain inference state dictionaries. The model card links to the measured validation and test results and compares them with the published values. [Paper, Table 1](https://arxiv.org/pdf/2608.20093#page=4)

## Evaluation

With the dataset, MANO files, and model release in place, run evaluation with the matching replay config and checkpoint. This example uses DexYCB-MV.

```bash
python src/eval.py \
  --config weights/configs/DexYCB_HandMvNet_eval.yaml \
  --checkpoint 'weights/dexycb/checkpoints/epoch=150-step=60702-val_mpjpe=5.974.ckpt'
```

For MVHand and HO3D-MV, use `MVHand_HandMvNet_eval.yaml` and `HO3D_HandMvNet_eval.yaml` with their corresponding checkpoints. Evaluation writes `val.json` and `test.json` to the config’s `eval_output_dir`. The replay configs set this to `outputs/handmvnet-replay/<dataset>/`.

## Training

Use a release configuration from [`configs/release/`](configs/release). This example trains the base DexYCB-MV model on one CUDA device. Set `CUDA_VISIBLE_DEVICES` and `--num-gpus` to match the GPUs you want to use.

```bash
CUDA_VISIBLE_DEVICES=0 python src/train.py \
  --config configs/release/DexYCB_HandMvNet.yaml \
  --num-gpus 1
```

## Inference speed

The speed benchmark runs the configured model on synthetic multiview input and includes mesh reconstruction. It uses `MANO_RIGHT.pkl`.

```bash
python src/eval_fps.py --config configs/release/HO3D_HandMvNet.yaml
```

## Citation

If you use HandMvNet, please cite the VISAPP paper. [Proceedings](https://www.scitepress.org/PublishedPapers/2025/131073/)

```bibtex
@inproceedings{Ali2025,
  author = {Ali, Muhammad Asad and Robertini, Nadia and Stricker, Didier},
  title = {{HandMvNet}: Real-Time 3D Hand Pose Estimation Using Multi-View Cross-Attention Fusion},
  booktitle = {Proceedings of the 20th International Joint Conference on Computer Vision,
               Imaging and Computer Graphics Theory and Applications, Volume 2: VISAPP},
  year = {2025},
  pages = {555--562},
  isbn = {978-989-758-728-3},
  issn = {2184-4321},
  doi = {10.5220/0013107300003912}
}
```

## Acknowledgments

HandMvNet draws on [Hand4Whole](https://github.com/mks0601/Hand4Whole_RELEASE), [HaMeR](https://github.com/geopavlakos/hamer), [GraFormer](https://github.com/Graformer/GraFormer), [POEM](https://github.com/lixiny/POEM), and [POEM-v2](https://github.com/JubSteven/POEM-v2). See the dataset cards for source citations and licenses.
