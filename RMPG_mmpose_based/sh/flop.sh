python tools/analysis_tools/get_flops.py  ./configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py --input-shape 256 192
python tools/analysis_tools/get_flops.py  configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res101_8xb64-210e_coco-256x192.py --input-shape 256 192

python tools/analysis_tools/get_flops.py  configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py --input-shape 256 256
