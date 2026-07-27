base_path=ckpts/32x16/config.yaml
ckpt_path=ckpts/32x16/pytorch_model.bin
iframe_ckpt_path="ckpts/I_frame/DLF.ckpt"
dataset_name=HEVC_B_96frames

gpu_idx=0
python test.py --base_path $base_path --ckpt_path $ckpt_path --gpu_idx $gpu_idx --qps 0 2 4 7 --dataset_name $dataset_name --iframe_ckpt_path $iframe_ckpt_path
