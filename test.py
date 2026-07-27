# ---------- import packages ----------
import torch
torch.set_grad_enabled(False)
from modeling.GVC1D import GVC1D
import os, sys,shutil
import imageio
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm
sys.path.append(os.getcwd())
sys.path.append(f"{os.getcwd()}/../")
import torchvision.utils as vutils
from omegaconf import OmegaConf
from evaluator import VideoMetric_test
from data.test_dataset_resize import test_dataset_resize
from modeling.dlf.src.models.codec_sq_fixbpp import Codec
import argparse

def round_up_to_256(n):
    if n % 256 == 0:
        return n
    return (n // 256 + 1) * 256

def save_btchw_tensor_as_videos(tensor, save_dir, fps=10, basename="video"):
    B, T, C, H, W = tensor.shape
    os.makedirs(save_dir, exist_ok=True)

    tensor = tensor.clamp(0, 1).cpu() 

    for b in range(B):
        frames = []
        for t in range(T):
            img = tensor[b, t]  # (C, H, W)
            img = (img * 255).byte().permute(1, 2, 0).numpy() 
            if C == 1:
                img = img.squeeze(-1)  
            frames.append(img)

        filename = os.path.join(save_dir, f"{basename}_{b}.mp4")
        imageio.mimsave(filename, frames, fps=fps)

def save_btchw_tensor_as_grid(tensor, save_path):

    B, T, C, H, W = tensor.shape
    tensor = tensor.reshape(B * T, C, H, W)
    grid = vutils.make_grid(tensor, nrow=T, padding=2, normalize=False)
    ndarr = (grid.clamp(0, 1) * 255).byte().cpu().permute(1, 2, 0).numpy()
    img = Image.fromarray(ndarr)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img.save(save_path)

@ torch.no_grad()
def test(opt):
    # define dataset
    test_set_name = opt["dataset_name"]
    test_loader = opt["dataset_loader"]

    # define device
    DEVICE = f"cuda:{opt['gpu']}" if opt["gpu"] >= 0 else "cpu"
    use_fp16 = opt.get("use_fp16", True) 

    # define model
    config_file = opt["base"]
    config_name = os.path.splitext(os.path.split(opt["base"])[1])[0]
    ckpt_file = opt["ckpt"]
    ckpt_name = os.path.splitext(os.path.split(opt["ckpt"])[1])[0]
    cfg = OmegaConf.load(config_file)
    print(f"\nckpt file {ckpt_file}\n")
    print(f"Using FP16: {use_fp16}\n")

    model = GVC1D(cfg)
    model.load_pretrained_weight(ckpt_file)
    model = model.to(DEVICE).eval()

    if use_fp16 and DEVICE != "cpu":
        model = model.half()
        print("Model converted to FP16")

    # I frame model
    I_frame_cfg = OmegaConf.load("modeling/dlf/codec_sq_fixbpp_for_test.yaml")
    I_frame_codec = Codec(**I_frame_cfg.model.params)
    sd = torch.load(opt["iframe_ckpt"], map_location="cpu")["state_dict"]
    sd = {k: v for k, v in sd.items() if not (k.startswith('img_loss') or k.startswith('loss.perceptual_loss'))}
    sd = {k: v for k, v in sd.items() if not (k in ["epoch_for_strategy", "lmbda_idx", "lmbda_list"])}
    I_frame_codec.load_state_dict(sd, strict=True)
    I_frame_codec.to(DEVICE).eval()

    # quality model
    quality_model = VideoMetric_test().to(DEVICE).eval()
    # test parameters
    reset_interval = opt['reset_interval']
    rate_gop_size = opt['rate_gop_size']
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]
    for qp in opt['qps']:
        # define output
        if opt['name_overwrite']:
            out_name = f"{test_set_name}_{opt['name_overwrite']}"
        else:
            out_name = f"{test_set_name}_{config_name}_{ckpt_name}"
        out_name = f"{out_name}_qp{qp}"
        if use_fp16:
            out_name = f"{out_name}_fp16"
        out_dir = os.path.join(opt["outdir"], f"{out_name}")
        img_dir = os.path.join(out_dir, f"recon")
        gt_dir = os.path.join(out_dir, f"gt")
        concat_dir = os.path.join(out_dir, f"concat")
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=False)
        os.makedirs(img_dir, exist_ok=False)
        os.makedirs(gt_dir, exist_ok=False)
        os.makedirs(concat_dir, exist_ok=False)
        
        # define output files
        detail_file = os.path.join(out_dir, f"details_{out_name}.xlsx")
        summary_file = os.path.join(out_dir, f"summary_{out_name}.xlsx")
        detail_df = pd.DataFrame()
        # loop over dataset
        for i, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            images= batch.to(DEVICE)
            if use_fp16 and DEVICE != "cpu":
                images = images.half()
            
            frame_num = images.shape[1]
            original_images = images.clone() # B x T x C x H x W
            # delete the padding area
            original_images = original_images[:, :, :, :opt['dataset_info']['patch_size_h'], :opt['dataset_info']['patch_size_w']]
            if use_fp16 and DEVICE != "cpu":
                original_images = original_images.float()
            qp_list = [qp for _ in range(original_images.shape[0])]
            ref_frame = images[:, 0, :, :, :].float()

            encoded,bpp_i = I_frame_codec.forward_one_frame(ref_frame,return_bpp=True)

            dpb = {
                "ref_frame": encoded.half() if use_fp16 and DEVICE != "cpu" else encoded,  # B x C x H x W
                "ref_feature": None,
                "long_term_mem": None,
            }
            reconstruct_images = torch.zeros_like(original_images).to(DEVICE).float()  # B x T x C x H x W
            reconstruct_images[:, 0, :, :, :] = encoded[:, :, :opt['dataset_info']['patch_size_h'], :opt['dataset_info']['patch_size_w']].float()
            bpps=torch.zeros((images.shape[0], frame_num), device=DEVICE)  # B x T
            lpips = torch.zeros((images.shape[0], frame_num), device=DEVICE)  # B x T
            dists = torch.zeros((images.shape[0], frame_num), device=DEVICE)  # B x T
            psnrs = torch.zeros((images.shape[0], frame_num), device=DEVICE)  # B x T
            msssims = torch.zeros((images.shape[0], frame_num), device=DEVICE)  # B x T

            bpps[:, 0] = bpp_i*opt['dataset_info']['scale_area']  # first frame is I frame
            I_frame_metric_out = quality_model(original_images[:, 0:1, :, :, :], reconstruct_images[:, 0:1, :, :, :], is_01=True)
            lpips[:, 0] = I_frame_metric_out['lpips']
            dists[:, 0] = I_frame_metric_out['dists']
            psnrs[:, 0] = I_frame_metric_out['psnr']
            msssims[:, 0] = I_frame_metric_out['msssim']

            save_btchw_tensor_as_grid(original_images[:, 0:1, :, :, :], os.path.join(gt_dir, f"{i:04d}_gt_000.png"))
            save_btchw_tensor_as_grid(reconstruct_images[:, 0:1, :, :, :], os.path.join(img_dir, f"{i:04d}_recon_000.png"))
            for frame_idx in range(1,frame_num):
                cur_frame=images[:,frame_idx,:,:,:]  # B x C x H x W

                if reset_interval > 0 and frame_idx % reset_interval == 1:
                    dpb["ref_feature"] = None
                    dpb["long_term_mem"] = None
                fa_idx = index_map[frame_idx % rate_gop_size]
                encoded = model.forward_one_frame(cur_frame, dpb, qp_list,fa_idx=fa_idx)
                dpb = encoded['dpb']
                reconstruct_images[:, frame_idx, :, :, :] = torch.clamp(dpb["ref_frame"].float(), 0.0, 1.0)[:,:, :opt['dataset_info']['patch_size_h'], :opt['dataset_info']['patch_size_w']]
                bpps[:, frame_idx] = encoded['bpp']*opt['dataset_info']['scale_area']
                P_frame_metric_out = quality_model(original_images[:, frame_idx:frame_idx+1, :, :, :], reconstruct_images[:, frame_idx:frame_idx+1, :, :, :], is_01=True)
                lpips[:, frame_idx] = P_frame_metric_out['lpips']
                dists[:, frame_idx] = P_frame_metric_out['dists']
                psnrs[:, frame_idx] = P_frame_metric_out['psnr']
                msssims[:, frame_idx] = P_frame_metric_out['msssim']

                # save gt image and reconstruct image
                save_btchw_tensor_as_grid(original_images[:, frame_idx:frame_idx+1, :, :, :], os.path.join(gt_dir, f"{i:04d}_gt_{frame_idx:03d}.png"))
                save_btchw_tensor_as_grid(reconstruct_images[:, frame_idx:frame_idx+1, :, :, :], os.path.join(img_dir, f"{i:04d}_recon_{frame_idx:03d}.png"))
            quality_this = {
                'bpp': bpps.mean().item(),
                'lpips': lpips.mean().item(),
                'dists': dists.mean().item(),
                'psnr': psnrs.mean().item(),
                'msssim': msssims.mean().item(),
            }
            
            save_dict = {
                'bpp': bpps.mean(dim=0).cpu().numpy(),
                'lpips': lpips.mean(dim=0).cpu().numpy(),
                'dists': dists.mean(dim=0).cpu().numpy(),
                'psnr': psnrs.mean(dim=0).cpu().numpy(),
                'msssim': msssims.mean(dim=0).cpu().numpy(),
            }
            # save to img_dir
            np.savez(os.path.join(img_dir, f"{i:04d}_metrics.npz"), **save_dict)
            quality_this["name"] = i
            # record to dataframe
            quality_this = pd.DataFrame(quality_this, index=[i])
            detail_df = pd.concat([detail_df, quality_this])
            
            # save videos
            save_btchw_tensor_as_videos(reconstruct_images, img_dir, basename=f"{i:04d}_recon_video")
            save_btchw_tensor_as_videos(original_images, gt_dir, basename=f"{i:04d}_gt_video")

            # for save memory
            torch.cuda.empty_cache()
        
        # save detail data frame
        detail_df.to_excel(detail_file)

        # save average frame
        avg_dict = detail_df.mean(numeric_only=True).to_dict()
        avg_dict['name'] = out_name
        pd.DataFrame([avg_dict]).to_excel(summary_file)
        print(avg_dict)

    return None

def init_func():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark  = False
    torch.manual_seed(0)
    torch.set_num_threads(1)
    np.random.seed(seed=0)


if __name__ == "__main__":
    init_func()
    parser = argparse.ArgumentParser(description="Example script with config")
    parser.add_argument("--base_path", type=str, default="default.yaml", help="Path to config file")
    parser.add_argument("--ckpt_path", type=str, default="default.ckpt", help="Path to checkpoint file")
    parser.add_argument("--gpu_idx", type=int, default=0, help="GPU index to use")
    parser.add_argument("--use_fp16", action="store_true", help="Use FP16 inference for speed")
    parser.add_argument("--qps", type=int, nargs='+', default=[0, 2, 4, 7], help="List of QP values to test")
    parser.add_argument("--dataset_name", type=str, default="all", help="Name of the dataset to test on")
    parser.add_argument("--iframe_ckpt_path", type=str, default="DLF_I_frame.ckpt", help="Path to I-frame codec checkpoint")

    parser.set_defaults(use_fp16=True) 

    args = parser.parse_args()
    if args.use_fp16:
        print("Using FP16 inference for speed")
    out_dir = os.path.dirname(args.ckpt_path)
    out_dir_w_reset = os.path.join(out_dir, "test_results_fp16_96frames")
    qps = args.qps
    dataset_dict = {
        'UVG_96frames': {
            'base': "datasets/PNG_BT709/UVG",
            'patch_size_w': 1792,
            'patch_size_h': 1024,
            'frames': 96,
        },
        'HEVC_B_96frames': {
            'base': "datasets/PNG_BT709/HEVC_B",
            'patch_size_w': 1792,
            'patch_size_h': 1024,
            'frames': 96,
        },
        'MCL-JCV_96frames': {
            'base': "datasets/PNG_BT709/MCL-JCV",
            'patch_size_w': 1792,
            'patch_size_h': 1024,
            'frames': 96,
        },
    }
    model_dict = {
        'GVC1D_bl32_w_reset32': {
            'base': args.base_path,
            'ckpt': args.ckpt_path,
            'outdir': out_dir_w_reset,
            'qps': qps,
            'reset_interval': 32,
            'rate_gop_size':8,
        },
    }
    
    gpu_idx = args.gpu_idx

    for k_dataset, v_dataset in dataset_dict.items():
        if k_dataset != args.dataset_name and args.dataset_name != "all":
            continue

        patch_size_h = round_up_to_256(v_dataset['patch_size_h'])
        patch_size_w = round_up_to_256(v_dataset['patch_size_w'])
        v_dataset['scale_area'] = patch_size_h * patch_size_w / (v_dataset['patch_size_h'] * v_dataset['patch_size_w'])
        print(f"Dataset {k_dataset} uses patch size {patch_size_h}x{patch_size_w}, scale_area: {v_dataset['scale_area']}")
        test_datasets=test_dataset_resize(v_dataset['base'], patch_h=patch_size_h, patch_w=patch_size_w, frame_num=v_dataset['frames'])
        test_dataloader=torch.utils.data.DataLoader(test_datasets, batch_size=1,num_workers=4, shuffle=False)
        for k_model, v_model in model_dict.items():
            
            opt = {
                'base': v_model['base'],
                'ckpt': v_model['ckpt'],
                'name_overwrite': k_model,
                'dataset_loader': test_dataloader,
                'dataset_name': k_dataset,
                'dataset_info': v_dataset,
                'outdir': v_model['outdir'] if 'outdir' in v_model else "test_results",
                'gpu': gpu_idx,
                'reset_interval': v_model['reset_interval'],
                'rate_gop_size': v_model['rate_gop_size'],
                'qps': v_model['qps'],
                'use_fp16': args.use_fp16,
                'iframe_ckpt': args.iframe_ckpt_path,
            }

            test(opt)


