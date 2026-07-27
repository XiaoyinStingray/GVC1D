# GVC1D

### Generative Video Compression in One Dimension

> **CVPR 2026**

[Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Zheng_Generative_Video_Compression_with_One-Dimensional_Latent_Representation_CVPR_2026_paper.pdf) |
[arXiv](https://arxiv.org/abs/2603.15302v1) |
[Project Page](https://gvc1d.github.io/)

## 📋 Overview

<p align="center">
  <img src="figures/pipeline.png" alt="GVC1D Pipeline" width="100%">
</p>

Recent generative video codecs (GVC) typically encode video into a 2D latent grid and employ high-capacity generative decoders for reconstruction. However, this paradigm leaves two key challenges in fully exploiting spatial-temporal redundancy: **spatially**, the 2D latent grid inevitably preserves intra-frame redundancy due to its rigid structure; **temporally**, it is less effective for modeling long-term correlations in a compact and semantically coherent manner.

**GVC1D** addresses these limitations by encoding video into extremely compact **1D latent tokens** conditioned on both short- and long-term contexts:

- **1D Latent Tokenization** — without the rigid 2D spatial correspondence, 1D latent tokens can adaptively attend to semantic regions and naturally facilitate token reduction, thereby reducing spatial redundancy
- **1D Memory** — provides semantically rich long-term context while maintaining low computational cost, thereby further reducing temporal redundancy
- **Global Attention** — cross-frame attention for short-term temporal modeling
- **Hyperprior Entropy Model** — learned entropy coding for efficient bitstream generation
- **GAN Training** — optional adversarial training for perceptual quality enhancement

GVC1D achieves superior compression efficiency, with bitrate reductions of **60.4% under LPIPS** and **68.8% under DISTS** on the HEVC Class B dataset, surpassing previous video compression methods.

## 📂 Project Structure

```
GVC1D/
├── configs/                    # Training configurations
│   ├── phase1/                 # Phase 1: pretraining configs
│   └── phase2/                 # Phase 2: main training configs
├── data/                       # Dataset loaders
├── datasets/                   # Dataset files and instructions (see datasets/README.md)
├── modeling/                   # Model architecture
│   ├── GVC1D.py                # Main model definition
│   ├── modules/                # Encoder, decoder, global attention, memory, losses, etc.
│   ├── entropy/                # Entropy model (hyperprior, compressive bottleneck)
│   ├── layers/                 # Transform layers and CUDA inference
│   └── dlf/                    # I-frame codec (DLF)
├── evaluator/                  # Evaluation metrics (PSNR, SSIM, LPIPS, DISTS, etc.)
├── scripts/                    # Training entry points
│   ├── pre_train.py            # Phase 1 pretraining script
│   └── train_tatitok.py        # Phase 2 main training script
├── utils/                      # Utilities (training, logging, LR schedulers, etc.)
├── ckpts/                      # Pretrained checkpoints (not tracked in git)
├── pretrain.sh                 # Phase 1 pretraining commands
├── train.sh                    # Phase 2 training commands (all stages)
├── test.sh                     # Evaluation commands
└── test.py                     # Evaluation script
```

## 🔧 Installation

### Prerequisites

- Linux x86-64 (required by the bundled entropy-coder extensions)
- Python 3.10
- CUDA 11.8
- 4x GPUs (for training with the default config)

The repository includes prebuilt entropy-coder extensions for CPython 3.10
(and legacy CPython 3.8 builds). Other operating systems, architectures, or
Python versions require rebuilding those extensions.

### Environment Setup

```bash
# Create conda environment
conda create -n GVC1D python=3.10
conda activate GVC1D

# Install PyTorch (CUDA 11.8)
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install -r requirements.txt
pip install pytorch-lightning --no-deps
pip install flash-attn --no-build-isolation
```

## 📦 Datasets

See [`datasets/README.md`](datasets/README.md) for detailed dataset preparation instructions. In summary:

| Dataset | Usage | Source |
|---------|-------|--------|
| **Vimeo-90K** | Codec stage1 & stage2 training | [TOFlow](http://toflow.csail.mit.edu/) |
| **Vimeo (original, 360p)** | Codec stage3 training | [Original Vimeo links](https://github.com/anchen1011/toflow/blob/master/data/original_vimeo_links.txt) |
| **OpenVid-HD** | Phase 1 pretraining + global attention & memory training | [NJU-PCALab/OpenVid-1M](https://github.com/NJU-PCALab/OpenVid-1M) |
| **HEVC Class B / MCL-JCV / UVG** | Evaluation (and Phase 1 validation) | See [datasets/README.md](datasets/README.md) |

The training path list `datasets/openvid_train.txt` (OpenVid-HD videos) is shared by Phase 1 pretraining and the Phase 2 global-attention/memory stages. Phase 1 validation uses the frame-pair list `datasets/videos_test_resize_sample_gap8.txt` (sampled from the evaluation sequences).

## 🏋️ Training

Training is organized into **two phases** with multiple progressive stages:

### Phase 1: Pretraining

Initialize the model weights from [TiTok](https://github.com/bytedance/1d-tokenizer) pretrained weights.

```bash
bash pretrain.sh
```

### Phase 2: Main Training

The full training pipeline consists of 9 progressive stages:

| Stage | Trainable Module | Dataset | Description |
|-------|--------|---------|-------------|
| codec_stage1_init | Codec only | Vimeo (JPG) | Initialize codec at low resolution |
| codec_stage2 | Full model | Vimeo (JPG) | End-to-end finetuning |
| codec_stage3 | Full model | Vimeo (360p) | End-to-end finetuning with longer sequences (up to 32 frames) |
| global_atten_stage1_init | Global attention only | OpenVid-HD | Initialize global attention module |
| global_atten_stage2_init | Global attention only | OpenVid-HD | Finetune global attention with cascade grouping |
| global_atten_stage3 | Full model | OpenVid-HD | End-to-end finetuning with global attention |
| memory_stage1_init | Memory only | OpenVid-HD | Initialize memory module |
| memory_stage2 | Full model | OpenVid-HD | End-to-end finetuning with memory |
| memory_gan | Full model | OpenVid-HD | GAN-based perceptual finetuning |

Run all stages sequentially:
```bash
bash train.sh
```

Each stage loads the checkpoint from the previous stage. Update the `init_weight` paths in `train.sh` accordingly.

## 📥 Model Weights

| Model | Description | Download |
|-------|-------------|----------|
| GVC1D (32x16) | GVC1D model (32 tokens, dim 16) | [Hugging Face](https://huggingface.co/jacob-zzh/GVC1D/tree/main/ckpts/32x16) |
| DLF I-frame | I-frame codec ([DLF](https://github.com/dlfcodec/Dual-generative-Latent-Fusion)) | [Hugging Face](https://huggingface.co/jacob-zzh/GVC1D/tree/main/ckpts/I_frame) |

Download all checkpoints into the expected directory structure:

```bash
hf download jacob-zzh/GVC1D --include "ckpts/**" --local-dir .
```

The resulting layout should be:

```
ckpts/
├── 32x16/                      # GVC1D model (32 tokens, dim 16)
│   ├── config.yaml
│   └── pytorch_model.bin
└── I_frame/                    # I-frame codec (DLF)
    └── DLF.ckpt
```

## 📊 Evaluation

### Run Evaluation

```bash
bash test.sh
```

You can modify `test.sh` to evaluate on different datasets:
```bash
# Evaluate on a specific dataset
python test.py \
    --base_path ckpts/32x16/config.yaml \
    --ckpt_path ckpts/32x16/pytorch_model.bin \
    --iframe_ckpt_path ckpts/I_frame/DLF.ckpt \
    --gpu_idx 0 \
    --qps 0 2 4 7 \
    --dataset_name HEVC_B_96frames  # Options: HEVC_B_96frames, UVG_96frames, MCL-JCV_96frames, all
```

Results will be saved to `ckpts/32x16/test_results_fp16_96frames/`.

## 📝 Citation

```bibtex
@InProceedings{Zheng_2026_CVPR,
  title={Generative Video Compression with One-Dimensional Latent Representation},
  author={Zheng, Zihan and Jia, Zhaoyang and Xue, Naifu and Li, Jiahao and Li, Bin and Guo, Zongyu and Zhang, Xiaoyi and Chen, Zhenghao and Li, Houqiang and Lu, Yan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  month={June},
  pages={41256--41265},
  year={2026}
}
```

## 🙏 Acknowledgements

This project builds upon the following works:

- [TiTok / TA-TiTok](https://github.com/bytedance/1d-tokenizer) — 1D tokenizer architecture
- [DLF](https://github.com/dlfcodec/Dual-generative-Latent-Fusion) — I-frame codec
- [OpenVid-1M](https://github.com/NJU-PCALab/OpenVid-1M) — Training dataset
- [Vimeo-90K](http://toflow.csail.mit.edu/) — Training dataset
