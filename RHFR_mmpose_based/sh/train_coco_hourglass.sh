
pip install -v -e .
CUDA_VISIBLE_DEVICES=0,1 bash ./tools/dist_train.sh configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py 2 
