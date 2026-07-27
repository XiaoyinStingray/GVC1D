"""Training script for TiTok.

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

Reference:
    https://github.com/huggingface/open-muse
"""
import math
import os
os.environ['ACCELERATE_DDP_FIND_UNUSED_PARAMETERS'] = 'true'
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path

from accelerate.utils import set_seed
from accelerate import Accelerator

import torch
from omegaconf import OmegaConf
from utils.logger import setup_logger
import numpy as np
from accelerate.utils import DistributedDataParallelKwargs

from utils.train_utils import (
    get_config, 
    create_model_and_loss_module,
    create_optimizer, create_dataloader,
    create_evaluator, auto_resume, save_checkpoint, 
    train_one_epoch,create_Iframe_codec)

def get_training_lambdas(lmbdas, qp_num):
    all_lmbdas = np.linspace(np.log(lmbdas[0]), np.log(lmbdas[1]), qp_num)
    all_lmbdas = np.exp(all_lmbdas)
    return all_lmbdas

def get_training_strategy(training_scheduling):
    # epoch, learning_rate, loss_scheme, train_seq_length, is_cascaded, patch_width, patch_height, task
    # phase: add codec module, 256 resolution
    if training_scheduling == 'codec_stage1_init':
        training_strategy = \
            [[0,   5e-5, "mse",     2, False, 256, 256, "none"]] * 4 +\
            [[4,   5e-5, "rdc_mse", 2, False, 256, 256, "none"]] * 1 +\
            [[5,   5e-5, "rdc_mse", 3, False, 256, 256, "none"]] * 1 +\
            [[6,   5e-5, "rdc_mse", 4, False, 256, 256, "c0t2"]] * 1 +\
            [[7,   5e-5, "rdc_mse", 6, False, 256, 256, "c2t1"]] * 1
    elif training_scheduling == 'codec_stage2':
        training_strategy = \
            [[0,   5e-5, "rdc_mse", 7, True, 256, 256, "none"]] * 4
    elif training_scheduling == 'codec_stage3':
        training_strategy = \
            [[0,   5e-5, "rdc_mse",  7, True,  256, 256]] * 1 +\
            [[1,   5e-5, "rdc_mse", 13, True,  256, 256]] * 1 +\
            [[2,   5e-5, "rdc_mse", 32, True,  256, 256]] * 6 +\
            [[8 ,  5e-6, "rdc_mse", 32, True,  256, 256]] * 5 +\
            [[13,  5e-5, "rdc_mse", 32, True,  256, 256]] * 1 +\
            [[14,  5e-6, "rdc_mse", 32, True,  256, 256]] * 16
    
    # phase: global attention, variable resolution
    elif training_scheduling == 'global_atten_stage1_init':
        training_strategy = \
            [[0,   5e-5, "rdc_mse", 2, False,  512, 512, "none"]] * 1 + \
            [[1,   5e-5, "rdc_mse", 3, False,  512, 512, "none"]] * 1 + \
            [[2,   5e-5, "rdc_mse", 4, False,  512, 512, "none"]] * 1 + \
            [[3,   5e-5, "rdc_mse", 6, False,  512, 512, "none"]] * 1
    elif training_scheduling == 'global_atten_stage2_init':
        training_strategy = \
            [[0,   5e-5, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[2,   5e-6, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[4,   5e-5, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[6,   5e-6, "rdc_mse", 33, True,  512, 512]] * 2
    elif training_scheduling == 'global_atten_stage3':
        training_strategy = \
            [[0,   5e-5, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[2,   5e-6, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[4,   5e-5, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[6,   5e-6, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[8,   5e-5, "rdc_mse", 33, True,  512, 512]] * 1 +\
            [[9,   5e-6, "rdc_mse", 33, True,  512, 512]] * 5 +\
            [[14,  5e-5, "rdc_mse", 33, True,  512, 512]] * 1 +\
            [[15,  5e-6, "rdc_mse", 33, True,  512, 512]] * 5 +\
            [[20,  5e-5, "rdc_mse", 33, True,  512, 512]] * 1 +\
            [[21,  5e-6, "rdc_mse", 33, True,  512, 512]] * 5 +\
            [[26,  5e-5, "rdc_mse", 33, True,  512, 512]] * 1 +\
            [[27,  5e-6, "rdc_mse", 33, True,  512, 512]]
    
    # phase: long-term modeling, variable resolution
    elif training_scheduling == 'memory_stage1_init':
        training_strategy = \
            [[0,   5e-5, "rdc_mse",  3, True,  512, 512]] * 1 +\
            [[1,   5e-5, "rdc_mse",  4, True,  512, 512]] * 1 +\
            [[2,   5e-5, "rdc_mse",  6, True,  512, 512]] * 1 +\
            [[3,   5e-5, "rdc_mse", 13, True,  512, 512]] * 1 +\
            [[4,   5e-5, "rdc_mse", 33, True,  512, 512]] * 1 +\
            [[5 ,  5e-6, "rdc_mse", 33, True,  512, 512]] 
    elif training_scheduling == 'memory_stage2':
        training_strategy = \
            [[0,   3e-6, "rdc_mse", 33, True,  512, 512]] * 2 +\
            [[2,   2e-6, "rdc_mse", 33, True,  512, 512]] * 3 +\
            [[5,   1e-6, "rdc_mse", 33, True,  512, 512]] * 10
    elif training_scheduling == 'memory_gan':
        training_strategy = \
            [[0,   1e-6, "rdc_mse_gan",  3, True,  512, 512]] * 1 +\
            [[1,   1e-6, "rdc_mse_gan",  5, True,  512, 512]] * 1 +\
            [[2,   1e-6, "rdc_mse_gan",  7, True,  512, 512]] * 1 +\
            [[3,   1e-6, "rdc_mse_gan", 13, True,  512, 512]] * 1 +\
            [[4,   1e-6, "rdc_mse_gan", 33, True,  512, 512]] * 10
    return training_strategy

def main():
    workspace = os.environ.get('WORKSPACE', '')
    if workspace:
        torch.hub.set_dir(workspace + "/models/hub")

    config = get_config()
    # Enable TF32 on Ampere GPUs.
    if config.training.enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    output_dir = config.experiment.output_dir
    os.makedirs(output_dir, exist_ok=True)
    config.experiment.logging_dir = os.path.join(output_dir, "logs")

    # Whether logging to Wandb or Tensorboard.
    tracker = "tensorboard"
    if config.training.enable_wandb:
        tracker = "wandb"

    if config.training.scheduling == 'codec_stage1_init' or 'memory' in config.training.scheduling or config.training.scheduling == 'global_atten_stage3':
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        accelerator = Accelerator(
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            mixed_precision=config.training.mixed_precision,
            log_with=tracker,
            project_dir=config.experiment.logging_dir,
            split_batches=False,
            kwargs_handlers=[ddp_kwargs],
        )
    else:
        accelerator = Accelerator(
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            mixed_precision=config.training.mixed_precision,
            log_with=tracker,
            project_dir=config.experiment.logging_dir,
            split_batches=False,
        )

    logger = setup_logger(name="GVC1D", log_level="INFO",
     output_file=f"{output_dir}/log{accelerator.process_index}.txt")

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers(config.experiment.name)
        config_path = Path(output_dir) / "config.yaml"
        logger.info(f"Saving config to {config_path}")
        OmegaConf.save(config, config_path)
        logger.info(f"Config:\n{OmegaConf.to_yaml(config)}")

    # If passed along, set the training seed now.
    if config.training.seed is not None:
        set_seed(config.training.seed, device_specific=True)
        
    accelerator.wait_for_everyone()

    model, ema_model, loss_module = create_model_and_loss_module(config, logger, accelerator)
    # create i frame codec model
    Iframe_codec_model = create_Iframe_codec(config, accelerator)

    qp_num = model.codec_model.get_qp_num()
    config.model.hyperprior.qp_num = qp_num
    lmbdas = config.losses.lmbdas
    training_lmbdas = get_training_lambdas(lmbdas, qp_num)

    training_gan_scalers = (training_lmbdas - lmbdas[0]) / lmbdas[1]

    optimizer, discriminator_optimizer = create_optimizer(config, logger, model, loss_module)

    train_dataloader, eval_dataloader = create_dataloader(config, logger)

    # Set up evaluator.
    evaluator = None
    if eval_dataloader is not None:
        evaluator = create_evaluator(config, logger, accelerator)

    # Prepare everything with accelerator.
    logger.info("Preparing model, optimizer and dataloaders")
    # The dataloader are already aware of distributed training, so we don't need to prepare them.
    model, loss_module, optimizer, discriminator_optimizer = accelerator.prepare(
        model, loss_module, optimizer, discriminator_optimizer
    )

    if config.training.use_ema:
        ema_model.to(accelerator.device)
    #get the training strategy
    training_strategy = get_training_strategy(config.training.scheduling)
    num_train_epochs = len(training_strategy)
    total_batch_size_without_accum = config.training.per_gpu_batch_size * accelerator.num_processes
    # max_train_examples is the total number of training examples, get it form the dataloader.
    max_train_examples = len(train_dataloader.dataset)
    num_batches = math.ceil(max_train_examples / total_batch_size_without_accum)
    num_update_steps_per_epoch = math.ceil(num_batches / config.training.gradient_accumulation_steps)

    # Start training.
    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {num_train_epochs}")
    logger.info(f"  max_train_examples = {max_train_examples}")
    logger.info(f"  Gradient Accumulation steps = {config.training.gradient_accumulation_steps}")
    logger.info(f"  Instantaneous batch size per gpu = { config.training.per_gpu_batch_size}")
    logger.info(f"""  Total train batch size (w. parallel, distributed & accumulation) = {(
        config.training.per_gpu_batch_size *
        accelerator.num_processes *
        config.training.gradient_accumulation_steps)}""")
    global_step = 0
    first_epoch = 0
    global_step, first_epoch = auto_resume(
        config, logger, accelerator, ema_model, num_update_steps_per_epoch*accelerator.num_processes,
        strict=True)

    for current_epoch in range(first_epoch, num_train_epochs):
        accelerator.print(f"Epoch {current_epoch}/{num_train_epochs-1} started.")
        # Get the current training strategy for this epoch.
        curr_strategy = training_strategy[current_epoch]
        logger.info(f"Training strategy: {curr_strategy}")
        lr = curr_strategy[1]
        loss_scheme = curr_strategy[2]
        train_seq_length = curr_strategy[3]
        is_cascaded = curr_strategy[4]
        patch_width = curr_strategy[5]
        patch_height = curr_strategy[6]
        #---------update training parameters---------
        # update learning rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        for param_group in discriminator_optimizer.param_groups:
            param_group["lr"] = lr
        # update loss module
        # loss_module.update_loss_scheme(loss_scheme)
        accelerator.unwrap_model(loss_module).update_loss_scheme(loss_scheme)
        # update data loader
        train_dataloader.dataset.set_frame_num(train_seq_length)
        if patch_width == 256 and patch_height == 256:
            train_dataloader.dataset.set_patch_size(patch_width, patch_height)
        if eval_dataloader is not None:
            eval_dataloader.dataset.set_frame_num(train_seq_length)
            eval_dataloader.dataset.set_patch_size(patch_width, patch_height)
        # update task
        if len(curr_strategy) > 7:
            curr_task = curr_strategy[7]
        else:
            curr_task = 'none'
        accelerator.unwrap_model(model).customize_task(curr_task)
        # --------  end update training parameters---------
        global_step = train_one_epoch(config, logger, accelerator,
                            model, ema_model, loss_module,
                            optimizer, discriminator_optimizer,
                            train_dataloader, eval_dataloader,
                            evaluator,
                            global_step,
                            qp_num=qp_num,
                            training_lmbdas=training_lmbdas,
                            training_gan_scalers=training_gan_scalers,
                            is_cascaded=is_cascaded,
                            Iframe_codec_model=Iframe_codec_model)
        if (current_epoch + 1) % config.training.checkpoint_save_interval == 0:
            logger.info(f"Saving checkpoint at epoch {current_epoch + 1}, global step {global_step}.")
            accelerator.wait_for_everyone()
            save_checkpoint(model, output_dir, accelerator, global_step, logger=logger)
            accelerator.wait_for_everyone()

    accelerator.wait_for_everyone()
    # Save checkpoint at the end of training.
    save_checkpoint(model, output_dir, accelerator, global_step, logger=logger)
    # Save the final trained checkpoint
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(model)
        if config.training.use_ema:
            ema_model.copy_to(model.parameters())
        model.save_pretrained_weight(output_dir)
    accelerator.end_training()


if __name__ == "__main__":
    main()