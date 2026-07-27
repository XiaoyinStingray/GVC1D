project_dir=outputs
# phase1 pretrain stage1, training steps=5k(enough), Training until the loss converges(better)
TATITOK_WEIGHT="<TATITOK_bl32_weights>"
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9999 --same_network scripts/pre_train.py config=configs/phase1/config.yaml \
    experiment.project="GVC1D_bl32_vae" \
    experiment.name="GVC1D_bl32_vae_pretrain_stage1" \
    experiment.output_dir=${project_dir}/pretrain_stage1 \
    training.per_gpu_batch_size=100 \
    experiment.init_weight=${TATITOK_WEIGHT} \

# phase1 pretrain stage2, training steps=20k(enough), Training until the loss converges(better)
PATH_TO_STAGE1_WEIGHT="<PATH_TO_PRETRAIN_STAGE1_WEIGHT>"
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9999 --same_network scripts/pre_train.py config=configs/phase1/config.yaml \
    experiment.project="GVC1D_bl32_vae" \
    experiment.name="GVC1D_bl32_vae_pretrain_stage2" \
    experiment.output_dir=${project_dir}/pretrain_stage2 \
    training.per_gpu_batch_size=64 \
    experiment.init_weight=${PATH_TO_STAGE1_WEIGHT} \
    model.training_module=None \

