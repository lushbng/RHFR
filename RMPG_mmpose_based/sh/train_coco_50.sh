
pip install -v -e .
CUDA_VISIBLE_DEVICES=0 bash ./tools/dist_train.sh ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py 1
