# For all stages, training until the loss and validation metrics converge is sufficient.
project_dir=outputs
# codec stage1 init
output_dir=${project_dir}/codec_stage1_init
init_weight="<PATH_TO_PRETRAIN_STAGE1_WEIGHT>"
dataset_path=datasets/vimeo_train_jpg/video/vimeo_train_jpg
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=128 \
    training.scheduling="codec_stage1_init" \
    experiment.init_weight="$init_weight" \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=4 \
    model.training_module="codec_module"

# codec stage2
output_dir=${project_dir}/codec_stage2
init_weight="<PATH_TO_CODEC_STAGE1_INIT_WEIGHT>"
dataset_path=datasets/vimeo_train_jpg/video/vimeo_train_jpg
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=16 \
    training.scheduling="codec_stage2" \
    experiment.init_weight="$init_weight" \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 

# codec stage3
output_dir=${project_dir}/codec_stage3
init_weight="<PATH_TO_CODEC_STAGE2_WEIGHT>"
dataset_path=datasets/vimeo_train32_360p_2/video/vimeo_train32_360p_2
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=4 \
    training.scheduling="codec_stage3" \
    experiment.init_weight="$init_weight" \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 

# global_atten_stage1_init
output_dir=${project_dir}/global_atten_stage1_init
init_weight="<PATH_TO_CODEC_STAGE3_WEIGHT>"
dataset_path=datasets/openvid_train.txt
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=4 \
    training.scheduling="global_atten_stage1_init" \
    experiment.init_weight="$init_weight" \
    experiment.generate_every=10000000 \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 \
    model.training_module="global_atten_module" \
    model.global_atten.use_global_atten=True

# global_atten_stage2_init
output_dir=${project_dir}/global_atten_stage2_init
init_weight="<PATH_TO_GLOBAL_ATTEN_STAGE1_INIT_WEIGHT>"
dataset_path=datasets/openvid_train.txt
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=1 \
    training.cascade_group=4 \
    training.scheduling="global_atten_stage2_init" \
    experiment.init_weight="$init_weight" \
    experiment.generate_every=10000000 \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 \
    model.training_module="global_atten_module" \
    model.global_atten.use_global_atten=True

# global_atten_stage3
output_dir=${project_dir}/global_atten_stage3
init_weight="<PATH_TO_GLOBAL_ATTEN_STAGE2_INIT_WEIGHT>"
dataset_path=datasets/openvid_train.txt
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=1 \
    training.cascade_group=4 \
    training.scheduling="global_atten_stage3" \
    training.save_every_steps=2000 \
    experiment.init_weight="$init_weight" \
    experiment.generate_every=10000000 \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 \
    model.global_atten.use_global_atten=True


# memory_stage1_init
output_dir=${project_dir}/memory_stage1_init
init_weight="<PATH_TO_GLOBAL_ATTEN_STAGE3_WEIGHT>"
dataset_path=datasets/openvid_train.txt
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=1 \
    training.cascade_group=4 \
    training.scheduling="memory_stage1_init" \
    experiment.init_weight="$init_weight" \
    experiment.generate_every=10000000 \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 \
    model.training_module="memory_module" \
    model.global_atten.use_global_atten=True \
    model.memory.use_memory=True

# memory_stage2
output_dir=${project_dir}/memory_stage2
init_weight="<PATH_TO_MEMORY_STAGE1_INIT_WEIGHT>"
dataset_path=datasets/openvid_train.txt
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=1 \
    training.cascade_group=4 \
    training.save_every_steps=2000 \
    training.scheduling="memory_stage2" \
    experiment.init_weight="$init_weight" \
    experiment.generate_every=10000000 \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 \
    model.global_atten.use_global_atten=True \
    model.memory.use_memory=True

# memory_gan
output_dir=${project_dir}/memory_gan
init_weight="<PATH_TO_MEMORY_STAGE2_WEIGHT>"
dataset_path=datasets/openvid_train.txt
name=$(basename "$output_dir")
accelerate launch --num_machines=1 --num_processes=4 --machine_rank=0 --main_process_ip=127.0.0.1 --main_process_port=9979 --same_network scripts/train_tatitok.py config=configs/phase2/config.yaml \
    experiment.name="$name" \
    experiment.output_dir="$output_dir" \
    training.per_gpu_batch_size=1 \
    training.cascade_group=3 \
    training.scheduling="memory_gan" \
    training.save_every_steps=2000 \
    experiment.init_weight="$init_weight" \
    experiment.generate_every=10000000 \
    dataset.train_path="$dataset_path" \
    dataset.sequence_repeat=1 \
    model.global_atten.use_global_atten=True \
    model.memory.use_memory=True