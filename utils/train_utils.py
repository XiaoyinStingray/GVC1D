"""Training utils.

Copyright (2024) Bytedance Ltd. and/or its affiliates

Licensed under the Apache License, Version 2.0 (the "License"); 
you may not use this file except in compliance with the License. 
You may obtain a copy of the License at 

    http://www.apache.org/licenses/LICENSE-2.0 

Unless required by applicable law or agreed to in writing, software 
distributed under the License is distributed on an "AS IS" BASIS, 
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. 
See the License for the specific language governing permissions and 
limitations under the License.
"""
import json
import os
import time
from pathlib import Path
import glob
from collections import defaultdict
import torch
from data import VideoFolder,test_dataset,ImagePaths,ResolutionBatchSampler
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from torch.optim import AdamW
from utils.lr_schedulers import get_scheduler
from modeling.modules import EMAModel, Codec_loss
from modeling.GVC1D import GVC1D
from modeling.dlf.src.models.codec_sq_fixbpp import Codec
import math
from evaluator import VideoMetric
from utils.viz_utils import make_viz_from_samples
import pprint
import numpy as np

import random

def generate_str(x):
    # print(x)
    # if only one element, return it
    if x.ndim == 0:
        return f'{x.item():.5f}'
    s = ''
    for a in x:
        s += f'{a.item():.5f}  '
    return s

def get_config():
    """Reads configs from a yaml file and terminal."""
    cli_conf = OmegaConf.from_cli()

    yaml_conf = OmegaConf.load(cli_conf.config)
    conf = OmegaConf.merge(yaml_conf, cli_conf)

    return conf


class AverageMeter(object):
    """Computes and stores the average and current value.
    
    This class is borrowed from
    https://github.com/pytorch/examples/blob/main/imagenet/main.py#L423
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def create_model_and_loss_module(config, logger, accelerator):
    """Creates GVC1D model and loss module."""
    logger.info("Creating model and loss module.")
    model_cls = GVC1D
    loss_cls = Codec_loss
    model = model_cls(config)

    if config.experiment.get("init_weight", ""):
        # If loading a pretrained weight
        model_weight = torch.load(config.experiment.init_weight, map_location="cpu")
        msg = model.load_state_dict(model_weight, strict=False)
        logger.info(f"loading weight from {config.experiment.init_weight}, msg: {msg}")

    # Create the EMA model.
    ema_model = None
    if config.training.use_ema:
        ema_model = EMAModel(model.parameters(), decay=0.999,
                            model_cls=model_cls, config=config)
        # Create custom saving and loading hooks so that `accelerator.save_state(...)` serializes in a nice format.
        def load_model_hook(models, input_dir):
            load_model = EMAModel.from_pretrained(os.path.join(input_dir, "ema_model"),
                                                  model_cls=model_cls, config=config)
            ema_model.load_state_dict(load_model.state_dict())
            ema_model.to(accelerator.device)
            del load_model

        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                ema_model.save_pretrained(os.path.join(output_dir, "ema_model"))

        accelerator.register_load_state_pre_hook(load_model_hook)
        accelerator.register_save_state_pre_hook(save_model_hook)

    # Create loss module along with discrminator.
    loss_module = loss_cls(config=config) if loss_cls is not None else None

    return model, ema_model, loss_module

def create_Iframe_codec(config, accelerator=None):
    I_frame_cfg = OmegaConf.load(config.I_frame_codec.config)

    # del original ckpt, and use dummy loss
    I_frame_codec = Codec(**I_frame_cfg.model.params)
    sd = torch.load(config.I_frame_codec.ckpt , map_location="cpu")["state_dict"]
    #delete the keys that start with 'img_loss' and 'loss.perceptual_loss'
    sd = {k: v for k, v in sd.items() if not (k.startswith('img_loss') or k.startswith('loss.perceptual_loss'))}
    #delete Unexpected key(s) in state_dict: "epoch_for_strategy", "lmbda_idx", "lmbda_list". 
    sd = {k: v for k, v in sd.items() if not (k in ["epoch_for_strategy", "lmbda_idx", "lmbda_list"])}
    I_frame_codec.load_state_dict(sd, strict=True)
    # eval 
    I_frame_codec.eval()
    for param in I_frame_codec.parameters():
        param.requires_grad = False
    if accelerator is not None:
        I_frame_codec.to(accelerator.device)
    return I_frame_codec

def create_optimizer(config, logger, model, loss_module, need_discrminator=True):
    """Creates optimizer and discrminator."""
    logger.info("Creating optimizers.")
    optimizer_config = config.optimizer.params
    learning_rate = optimizer_config.learning_rate

    optimizer_type = config.optimizer.name
    if optimizer_type == "adamw":
        optimizer_cls = AdamW
    else:
        raise ValueError(f"Optimizer {optimizer_type} not supported")

    # Exclude terms we may not want to apply weight decay.
    exclude = (lambda n, p: p.ndim < 2 or "ln" in n or "bias" in n or 'latent_tokens' in n 
               or 'mask_token' in n or 'embedding' in n or 'norm' in n or 'gamma' in n or 'embed' in n)
    include = lambda n, p: not exclude(n, p)
    named_parameters = list(model.named_parameters())
    gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
    rest_params = [p for n, p in named_parameters if include(n, p) and p.requires_grad]
    
    logger.info("Model parameters:")
    total_require_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total trainable parameters: {total_require_params / 1e6:.2f}M")
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total parameters: {total_params / 1e6:.2f}M")
    # print all required parameters
    for n, p in named_parameters:
        if p.requires_grad:
            logger.info(f"Parameter {n} requires grad: {p.requires_grad}, shape: {p.shape}")
    optimizer = optimizer_cls(
        [
            {"params": gain_or_bias_params, "weight_decay": 0.},
            {"params": rest_params, "weight_decay": optimizer_config.weight_decay},
        ],
        lr=learning_rate,
        betas=(optimizer_config.beta1, optimizer_config.beta2)
    )

    if need_discrminator:
        discriminator_learning_rate = optimizer_config.discriminator_learning_rate
        discriminator_named_parameters = list(loss_module.named_parameters())
        discriminator_gain_or_bias_params = [p for n, p in discriminator_named_parameters if exclude(n, p) and p.requires_grad]
        discriminator_rest_params = [p for n, p in discriminator_named_parameters if include(n, p) and p.requires_grad]

        discriminator_optimizer = optimizer_cls(
            [
                {"params": discriminator_gain_or_bias_params, "weight_decay": 0.},
                {"params": discriminator_rest_params, "weight_decay": optimizer_config.weight_decay},
            ],
            lr=discriminator_learning_rate,
            betas=(optimizer_config.beta1, optimizer_config.beta2)
        )
    else:
        discriminator_optimizer = None

    return optimizer, discriminator_optimizer


def create_lr_scheduler(config, logger, accelerator, optimizer, discriminator_optimizer=None):
    """Creates learning rate scheduler and discrminator."""
    logger.info("Creating lr_schedulers.")
    lr_scheduler = get_scheduler(
        config.lr_scheduler.scheduler,
        optimizer=optimizer,
        num_training_steps=config.training.max_train_steps * accelerator.num_processes,
        num_warmup_steps=config.lr_scheduler.params.warmup_steps * accelerator.num_processes,
        base_lr=config.lr_scheduler.params.learning_rate,
        end_lr=config.lr_scheduler.params.end_lr,
    )
    if discriminator_optimizer is not None:
        discriminator_lr_scheduler = get_scheduler(
            config.lr_scheduler.scheduler,
            optimizer=discriminator_optimizer,
            num_training_steps=config.training.max_train_steps * accelerator.num_processes - config.losses.discriminator_start,
            num_warmup_steps=config.lr_scheduler.params.warmup_steps * accelerator.num_processes,
            base_lr=config.lr_scheduler.params.learning_rate,
            end_lr=config.lr_scheduler.params.end_lr,
        )
    else:
        discriminator_lr_scheduler = None
    return lr_scheduler, discriminator_lr_scheduler


def create_dataloader(config, logger):
    """Creates data loader for training and testing."""
    logger.info("Creating dataloaders.")
    if 'codec' in config.training.scheduling:
        train_dataset = VideoFolder(config.dataset.train_path, 256, 256, sequence_repeat=config.dataset.sequence_repeat)
        train_dataloader=DataLoader(train_dataset, batch_size=config.training.per_gpu_batch_size,
                        num_workers=config.dataset.num_workers_per_gpu, shuffle=True)
        test_datasets = test_dataset(config.dataset.test_path, 256, 256)
        test_dataloader=DataLoader(test_datasets, batch_size=config.training.per_gpu_batch_size,
                        num_workers=config.dataset.num_workers_per_gpu, shuffle=False)
    else:
        train_dataset = ImagePaths(config.dataset.train_path)
        batch_sampler = ResolutionBatchSampler(train_dataset, batch_size=config.training.per_gpu_batch_size, drop_last=True, shuffle=True)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, num_workers=config.dataset.num_workers_per_gpu, pin_memory=True, batch_sampler=batch_sampler)
        test_datasets = test_dataset(config.dataset.test_path, 256, 256)
        test_dataloader=DataLoader(test_datasets, batch_size=config.training.per_gpu_batch_size,
                        num_workers=config.dataset.num_workers_per_gpu, shuffle=False)
    return train_dataloader, test_dataloader


def create_evaluator(config, logger, accelerator):
    """Creates evaluator."""
    logger.info("Creating evaluator.")
    evaluator = VideoMetric()
    evaluator.to(accelerator.device)
    return evaluator


def auto_resume(config, logger, accelerator, ema_model,
                num_update_steps_per_epoch, strict=True):
    """Auto resuming the training."""
    global_step = 0
    first_epoch = 0
    # If resuming training.
    if config.experiment.resume:            
        accelerator.wait_for_everyone()
        local_ckpt_list = list(glob.glob(os.path.join(
            config.experiment.output_dir, "checkpoint*")))
        logger.info(f"All globbed checkpoints are: {local_ckpt_list}")
        if len(local_ckpt_list) >= 1:
            if len(local_ckpt_list) > 1:
                fn = lambda x: int(x.split('/')[-1].split('-')[-1])
                checkpoint_paths = sorted(local_ckpt_list, key=fn, reverse=True)
            else:
                checkpoint_paths = local_ckpt_list
            global_step = load_checkpoint(
                Path(checkpoint_paths[0]),
                accelerator,
                logger=logger,
                strict=strict
            )
            if config.training.use_ema:
                ema_model.set_step(global_step)
            first_epoch = round(global_step / num_update_steps_per_epoch)
        else:
            logger.info("Training from scratch.")
    return global_step, first_epoch


def train_one_epoch(config, logger, accelerator,
                    model, ema_model, loss_module,
                    optimizer, discriminator_optimizer,
                    train_dataloader, eval_dataloader,
                    evaluator,
                    global_step,
                    qp_num=None,
                    training_lmbdas=None,
                    training_gan_scalers=None,
                    is_cascaded=False,
                    Iframe_codec_model=None):
    """One epoch training."""
    batch_time_meter = AverageMeter()
    data_time_meter = AverageMeter()
    end = time.time()

    model.train()

    autoencoder_logs = defaultdict(float)
    discriminator_logs = defaultdict(float)
    for i, batch in enumerate(train_dataloader):
        model.train()
        images = batch.to(
            accelerator.device, memory_format=torch.contiguous_format, non_blocking=True
        ) # B,t,3,h,w
        data_time_meter.update(time.time() - end)

        with accelerator.accumulate([model, loss_module]): 
            batch_size = images.shape[0]
            frame_nums = images.shape[1]
            frame_stop = 2 if is_cascaded else frame_nums
            if config.training.get("cascade_group", 0)>0 and is_cascaded:
                frame_stop = math.ceil((frame_nums-1)/config.training.cascade_group)+1
            qp = [random.randint(0, qp_num - 1) for _ in range(batch_size)]
            curr_lmbdas = torch.tensor([training_lmbdas[i] for i in qp],
                                    dtype= images.dtype, device=images.device)
            curr_gan_scalers = torch.tensor([training_gan_scalers[i] for i in qp],
                                    dtype= images.dtype, device=images.device)
            ref_frame = images[:, 0, :, :, :]  # B x C x H x W
            with torch.no_grad():  
                Iframe_codec_model.eval()                             
                ref_frame = Iframe_codec_model.forward_one_frame(ref_frame)
            dpb = {
                "ref_frame": ref_frame,
                "ref_feature": None,
                "long_term_mem": None,
            }
            for frame_idx in range(1, frame_stop):
                # optimize generator
                if is_cascaded:
                    cur_frame = images[:,1:,:,:,:]
                else:
                    cur_frame = images[:,frame_idx:frame_idx+1,:,:,:]
                if config.training.get("cascade_group", 0)>0 and is_cascaded:
                    cur_frame = images[:,1 + (frame_idx-1)*config.training.cascade_group : 1 + frame_idx*config.training.cascade_group,:,:,:]
                # print('cur_frame shape:',cur_frame.shape)
                out_net = model(cur_frame, dpb, qp,group_cascade=(config.training.get("cascade_group", 0)>0 and is_cascaded))
                p_frame_num = frame_nums-1 if is_cascaded else 1
                if config.training.get("cascade_group", 0)>0 and is_cascaded:
                    p_frame_num = cur_frame.shape[1]

                dpb["ref_frame"] = None
                loss,out = loss_module(out_net, curr_lmbdas, curr_gan_scalers, cur_frame, p_frame_num,net_g=accelerator.unwrap_model(model))

                # Gather the losses across all processes for logging.
                autoencoder_logs = {}
                for k, v in out.items():
                    if k in ["discriminator_factor", "d_weight"]:
                        if type(v) == torch.Tensor:
                            try:
                                autoencoder_logs["train/" + k] = v.cpu().item()
                            except:
                                autoencoder_logs["train/" + k] = v.cpu().mean().item()
                        else:
                            autoencoder_logs["train/" + k] = v
                    elif k in ["bpp_q","bpp_q_y","bpp_q_z","reconstruction_loss"]:
                        autoencoder_logs["train/" + k] = v.cpu()
                    else:
                        autoencoder_logs["train/" + k] = accelerator.gather(v).mean().item()

                accelerator.backward(loss)
                # if have nan in gradients, skip the step
                if any(
                    p.requires_grad and p.grad is not None and torch.isnan(p.grad).any()
                    for p in model.parameters()
                ):
                    print('skipping step due to NaN gradients')
                    logger.warning(f"NaN gradients detected at step {global_step + 1}, skipping step.")
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if config.training.max_grad_norm is not None and accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)

                optimizer.step()

                # Log gradient norm before zeroing it.
                if (
                    accelerator.sync_gradients
                    and (global_step + 1) % config.experiment.log_grad_norm_every == 0
                    and accelerator.is_main_process
                ):
                    log_grad_norm(model, accelerator, global_step + 1)

                optimizer.zero_grad(set_to_none=True)

                # Train discriminator.
                discriminator_logs = defaultdict(float)
                if accelerator.unwrap_model(loss_module).should_discriminator_be_trained:
                    discriminator_logs = defaultdict(float)
                    if config.training.get("cascade_group", 0)>0 and is_cascaded:
                        if frame_idx == frame_stop -1:
                            prev_frame = images[:,(frame_idx-1)*config.training.cascade_group : -1,:,:,:]
                        else:
                            prev_frame = images[:,(frame_idx-1)*config.training.cascade_group : frame_idx*config.training.cascade_group,:,:,:]
                    else:
                        prev_frame=images[:,:-1,:,:,:]
                    discriminator_loss, loss_dict_discriminator = loss_module(
                        out_net, curr_lmbdas, curr_gan_scalers, cur_frame, p_frame_num,mode="discriminator",prev_frame=prev_frame)

                    # Gather the losses across all processes for logging.
                    for k, v in loss_dict_discriminator.items():
                        if k in ["logits_real", "logits_fake"]:
                            if type(v) == torch.Tensor:
                                discriminator_logs["train/" + k] = v.cpu().item()
                            else:
                                discriminator_logs["train/" + k] = v
                        else:
                            discriminator_logs["train/" + k] = accelerator.gather(v).mean().item()

                    accelerator.backward(discriminator_loss)

                    if config.training.max_grad_norm is not None and accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(loss_module.parameters(), config.training.max_grad_norm)

                    discriminator_optimizer.step()
            
                    # Log gradient norm before zeroing it.
                    if (
                        accelerator.sync_gradients
                        and (global_step + 1) % config.experiment.log_grad_norm_every == 0
                        and accelerator.is_main_process
                    ):
                        log_grad_norm(loss_module, accelerator, global_step + 1)
                    
                    discriminator_optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            if config.training.use_ema:
                ema_model.step(model.parameters())
            batch_time_meter.update(time.time() - end)
            end = time.time()

            if (global_step + 1) % config.experiment.log_every == 0:
                samples_per_second_per_gpu = (
                    config.training.gradient_accumulation_steps * config.training.per_gpu_batch_size / batch_time_meter.val
                )
                lr = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"Data (t): {data_time_meter.val:0.4f}, {samples_per_second_per_gpu:0.2f}/s/gpu "
                    f"Batch (t): {batch_time_meter.val:0.4f} "
                    f"LR: {lr:0.6f} "
                    f"Step: {global_step + 1} "
                    f"Total Loss: {autoencoder_logs['train/total_loss']:0.4f} "
                    f"bpp_loss: {autoencoder_logs['train/bpp_loss']} "
                    f"Recon Loss: {generate_str(autoencoder_logs['train/reconstruction_loss'])} "
                    f"bpp_q: {generate_str(autoencoder_logs['train/bpp_q'])} "
                    f"bpp_q_y: {generate_str(autoencoder_logs['train/bpp_q_y'])} "
                    f"bpp_q_z: {generate_str(autoencoder_logs['train/bpp_q_z'])} "
                )
                logs = {
                    "lr": lr,
                    "lr/generator": lr,
                    "samples/sec/gpu": samples_per_second_per_gpu,
                    "time/data_time": data_time_meter.val,
                    "time/batch_time": batch_time_meter.val,
                }
                logs.update(autoencoder_logs)
                logs.update(discriminator_logs)
                accelerator.log(logs, step=global_step + 1)

                # Reset batch / data time meters per log window.
                batch_time_meter.reset()
                data_time_meter.reset()

            # Save model checkpoint.
            if config.training.save_every_steps >=0 and (global_step + 1) % config.training.save_every_steps == 0:
                save_path = save_checkpoint(
                    model, config.experiment.output_dir, accelerator, global_step + 1, logger=logger)
                # Wait for everyone to save their checkpoint.
                accelerator.wait_for_everyone()
            # Generate images.
            if (global_step + 1) % config.experiment.generate_every == 0 and accelerator.is_main_process:
                # Store the model parameters temporarily and load the EMA parameters to perform inference.
                if config.training.get("use_ema", False):
                    ema_model.store(model.parameters())
                    ema_model.copy_to(model.parameters())

                reconstruct_images(
                    model,
                    images[:config.training.num_generated_images],
                    accelerator,
                    global_step + 1,
                    config.experiment.output_dir,
                    logger=logger,
                    config=config,
                    Iframe_codec_model=Iframe_codec_model
                )

                if config.training.get("use_ema", False):
                    # Switch back to the original model parameters for training.
                    ema_model.restore(model.parameters())


            if eval_dataloader is not None and (global_step + 1) % config.experiment.eval_every == 0:
                logger.info(f"Computing metrics on the validation set.")
                if config.training.get("use_ema", False):
                    ema_model.store(model.parameters())
                    ema_model.copy_to(model.parameters())
                    # Eval for EMA.
                    eval_scores = eval_reconstruction(
                        model,
                        eval_dataloader,
                        accelerator,
                        evaluator,
                        global_step=global_step + 1,
                        output_dir=config.experiment.output_dir,
                        config=config,
                        Iframe_codec_model=Iframe_codec_model
                    )
                    logger.info(
                        f"EMA EVALUATION "
                        f"Step: {global_step + 1} "
                    )
                    logger.info(pprint.pformat(eval_scores))
                    if accelerator.is_main_process:
                        eval_log = {f'ema_eval/'+k: v for k, v in eval_scores.items()}
                        accelerator.log(eval_log, step=global_step + 1)
                    if config.training.get("use_ema", False):
                        # Switch back to the original model parameters for training.
                        ema_model.restore(model.parameters())
                else:
                    # Eval for non-EMA.
                    eval_scores = eval_reconstruction(
                        model,
                        eval_dataloader,
                        accelerator,
                        evaluator,
                        global_step=global_step + 1,
                        output_dir=config.experiment.output_dir,
                        config=config,
                        Iframe_codec_model=Iframe_codec_model
                    )

                    logger.info(
                        f"Non-EMA EVALUATION "
                        f"Step: {global_step + 1} "
                    )
                    logger.info(pprint.pformat(eval_scores))
                    if accelerator.is_main_process:
                        eval_log = {f'eval/'+k: v for k, v in eval_scores.items()}
                        accelerator.log(eval_log, step=global_step + 1)

                accelerator.wait_for_everyone()

            global_step += 1
    return global_step


@torch.no_grad()
def eval_reconstruction(
    model,
    eval_loader,
    accelerator,
    evaluator,
    global_step=None,
    output_dir=None,
    config=None,
    Iframe_codec_model=None
):
    model.eval()
    local_model = accelerator.unwrap_model(model)
    qps = [0, config.model.hyperprior.qp_num - 1]
    if config.model.hyperprior.qp_num==1:
        qps = [0]
    bpp={qp : [] for qp in qps}
    lpips={qp : [] for qp in qps}
    dists={qp : [] for qp in qps}
    is_first_batch = True
    for batch in eval_loader:
        images = batch.to(
            accelerator.device, memory_format=torch.contiguous_format, non_blocking=True
        )
        original_images = torch.clone(images)
        for qp in qps:
            qp_list = [qp for _ in range(original_images.shape[0])]
            ref_frame = images[:, 0, :, :, :]  # B x C x H x W
            frame_nums = images.shape[1]
            if frame_nums > 0:                      
                ref_frame = Iframe_codec_model.forward_one_frame(ref_frame)
            dpb = {
                "ref_frame": ref_frame,
                "ref_feature": None,
                "long_term_mem": None,
            }
            # optimize generator
            cur_frame = images[:,1:,:,:,:]
            out_net = local_model(cur_frame, dpb, qp_list)
            # with torch.autocast("cuda", dtype=dtype, enabled=accelerator.mixed_precision != "no"):
                # out_net = accelerator.unwrap_model(model).forward(cur_frame, dpb, qp)
            bpp[qp].append(out_net['bpp'].reshape(-1).cpu().numpy()) # [B*T]
            reconstruct_images=out_net['x_hat'] # B x T x C x H x W
            if reconstruct_images.ndim ==4:
                reconstruct_images = reconstruct_images.unsqueeze(1)
            reconstruct_images = torch.clamp(reconstruct_images, 0.0, 1.0)
            # Compute metrics.
            metric_out = evaluator(original_images[:, 1:, :, :, :], reconstruct_images, is_01=True)
            lpips[qp].append(metric_out['lpips'].cpu().numpy()) #[B*T]
            dists[qp].append(metric_out['dists'].cpu().numpy()) #[B*T]
            # Log images.
            if is_first_batch and accelerator.is_main_process:
                images_for_saving, images_for_logging = make_viz_from_samples(
                    original_images[:2,1:,:,:,:],
                    reconstruct_images[:2,:,:,:,:]
                )
                # Log locally.
                root = Path(output_dir) / "test_images"
                os.makedirs(root, exist_ok=True)
                for i,img in enumerate(images_for_saving):
                    filename = f"{global_step:08}_s-{i:03}-qp{qp}.png"
                    path = os.path.join(root, filename)
                    img.save(path)
                is_first_batch = False
    # Gather all metrics.
    out_dict = {}
    for qp in qps:
        #get mean bpp, lpips, dists
        # first flatten the lists
        bpp[qp] = np.concatenate(bpp[qp])
        lpips[qp] = np.concatenate(lpips[qp])
        dists[qp] = np.concatenate(dists[qp])
        # then get mean
        bpp[qp] = np.mean(bpp[qp])
        lpips[qp] = np.mean(lpips[qp])
        dists[qp] = np.mean(dists[qp])
        #out dict
        out_dict[f"bpp_qp{qp}"] = bpp[qp]
        out_dict[f"lpips_qp{qp}"] = lpips[qp]
        out_dict[f"dists_qp{qp}"] = dists[qp]
            
    model.train()
    return out_dict

@torch.no_grad()
def reconstruct_images(model, original_images, accelerator, 
                    global_step, output_dir, logger, config=None, Iframe_codec_model=None):
    logger.info("Reconstructing images...")
    original_images = torch.clone(original_images)
    model.eval()
    qps = [0, config.model.hyperprior.qp_num - 1]
    for qp in qps:
        qp_list = [qp for _ in range(original_images.shape[0])]
        pre_frame = original_images[:, 0, :, :, :] # B x C x H x W
        frame_nums = original_images.shape[1]
        if frame_nums > 0:                      
            pre_frame = Iframe_codec_model.forward_one_frame(pre_frame)
        dpb = {
            'ref_frame': pre_frame,
            'ref_feature': None,
            "long_term_mem": None,
        }
        curr_frame = original_images[:, 1:, :, :, :]
        reconstructed_images= accelerator.unwrap_model(model).forward(curr_frame, dpb, qp_list)["x_hat"] # B x T x C x H x W
        if reconstructed_images.ndim == 4:
            reconstructed_images = reconstructed_images.unsqueeze(1)
        #concat the pre_frame and reconstructed_images
        reconstruct_images_list = torch.cat([pre_frame.unsqueeze(1), reconstructed_images], dim=1) # B x T+1 x C x H x W
        images_for_saving, images_for_logging = make_viz_from_samples(
            original_images,
            reconstruct_images_list,
        )
        # Log images.
        if config.training.enable_wandb:
            accelerator.get_tracker("wandb").log_images(
                {f"Train Reconstruction": images_for_saving},
                step=global_step
            )
        else:
            accelerator.get_tracker("tensorboard").log_images(
                {"Train Reconstruction": images_for_logging}, step=global_step
            )
        # Log locally.
        root = Path(output_dir) / "train_images"
        os.makedirs(root, exist_ok=True)
        for i,img in enumerate(images_for_saving):
            filename = f"{global_step:08}_s-{i:03}-qp{qp}.png"
            path = os.path.join(root, filename)
            img.save(path)

    model.train()

def save_checkpoint(model, output_dir, accelerator, global_step, logger) -> Path:
    save_path = Path(output_dir) / f"checkpoint-{global_step}"

    state_dict = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained_weight(
            save_path / "unwrapped_model",
            save_function=accelerator.save,
            state_dict=state_dict,
        )
        json.dump({"global_step": global_step}, (save_path / "metadata.json").open("w+"))
        logger.info(f"Saved state to {save_path}")

    accelerator.save_state(save_path)
    return save_path


def load_checkpoint(checkpoint_path: Path, accelerator, logger, strict=True):
    logger.info(f"Load checkpoint from {checkpoint_path}")

    accelerator.load_state(checkpoint_path, strict=strict)
    
    with open(checkpoint_path / "metadata.json", "r") as f:
        global_step = int(json.load(f)["global_step"])

    logger.info(f"Resuming at global_step {global_step}")
    return global_step


def log_grad_norm(model, accelerator, global_step):
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads = param.grad.detach().data
            grad_norm = (grads.norm(p=2) / grads.numel()).item()
            accelerator.log({"grad_norm/" + name: grad_norm}, step=global_step)