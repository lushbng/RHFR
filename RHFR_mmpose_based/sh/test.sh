
CUDA_VISIBLE_DEVICES=0 bash ./tools/dist_test.sh ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py checkpoint_path 1
CUDA_VISIBLE_DEVICES=0 bash ./tools/dist_test.sh ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res101_8xb64-210e_coco-256x192.py checkpoint_path 1
CUDA_VISIBLE_DEVICES=0 bash ./tools/dist_test.sh ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py checkpoint_path 1


