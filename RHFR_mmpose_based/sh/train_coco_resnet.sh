#!/bin/bash
eval "$(conda shell.bash hook)"
echo "等待完成开始执行后续操作"

conda activate hrnet 
cd /home/lsb/mmpose_xiugai1_for_resnet
pip install -v -e .
# CUDA_VISIBLE_DEVICES=0,1,2,3   bash ./tools/dist_train.sh configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py 4 --cfg-options train_dataloader.batch_size=128 val_dataloader.batch_size=64 &
CUDA_VISIBLE_DEVICES=0,1,2,3,4  bash ./tools/dist_train.sh ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py 5   --cfg-options train_dataloader.batch_size=128 val_dataloader.batch_size=64 &
# CUDA_VISIBLE_DEVICES=0,1,2,3,4 bash ./tools/dist_train.sh  ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res101_8xb64-210e_coco-256x192.py 5   --cfg-options train_dataloader.batch_size=103 val_dataloader.batch_size=64 &
echo $! > /tmp/mmpose_xiugai1_for_resnet.pid


