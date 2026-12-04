Update: The RHFR code has been uploaded. The model weights and an updated README will be released soon. All other content remains unchanged.


## Recursive Hierarchical Feature Refinement for Human Pose Estimation (Ours, New)
> Using Node Attention
# Main Results
## Results on COCO val2017 with detector having human AP of 56.4 on COCO val2017 dataset
| Method            | Input size | #Params | Backbone |    AP |config|log|weight|
|--------------------|------------|---------|--------|-------|----|----|-------|
| Hourglass+RHFR<sub>G=[2,2]          |    256x256 | 95.5M   |   Hourglass52 | 0.729  |[config](RHFR_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train51.1/train.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train51.1/best_coco_AP_epoch_191.pth)
| SWIN+RHFR<sub>G=[2,2]     |    256x192 | 93.2M   |   SWIN-B | 0.740  |[config](RHFR_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_swin-b-p4-w7_8xb32-210e_coco-256x192.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train50.3/20260718_161453.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train50.3/best_coco_AP_epoch_210.pth)
| ViTPose+RHFR<sub>G=[2,2]             |    256x192 | 90.6M   |   ViTPose-B| 0.759 |[config](RMPG_vitpose_based/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192_source.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train49.3.4.0/20260714_230743.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train49.3.4.0/best_AP_epoch_200.pth)
| ProbPose+RHFR<sub>G=[2,2]     |    256x192 | 41.7M   | ProbPose-S| 0.677  |[config]()|[log](https://huggingface.co/dayi212/RHFR/blob/main/train55.1/20260802_111252.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train55.1/best_COCO_AP_epoch_210.pth)
| SimpleBaselines+RHFR<sub>G=[2,2]     |    256x192 | 34.04M   |   ResNet-50 | 0.722  |[config](RHFR_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train53.0/20260728_110459.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train53.0/best_coco_AP_epoch_210.pth)
| MSPN+RHFR<sub>G=[2,2]     |    256x192 | 25.7M   |   MSPN_50  | 0.730 |[config](RHFR_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_mspn50_8xb32-210e_coco-256x192.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train50.1_%E5%86%8D%E4%BC%98%E5%8C%96/20260717_102745.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train50.1_%E5%86%8D%E4%BC%98%E5%8C%96/best_coco_AP_epoch_210.pth)
| RSN+RHFR<sub>G=[4,2]     |    256x192 | 19.4M   |   RSN_50  | 0.728 |[config](RHFR_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_rsn50_8xb32-210e_coco-256x192.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train50.2_%E5%86%8D%E4%BC%98%E5%8C%96/20260717_013203.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train50.2_%E5%86%8D%E4%BC%98%E5%8C%96/best_coco_AP_epoch_210.pth)
| Shufflenet+RHFR<sub>G=[2,2]     |    256x192 | 7.7M   |   Shufflenet_v2 | 0.616  |[config](RHFR_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_shufflenetv2_8xb64-210e_coco-256x192.py)|[log](https://huggingface.co/dayi212/RHFR/blob/main/train52/20260720_104741.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train52/best_coco_AP_epoch_210.pth)
| GTPT+RHFR<sub>G=[2,2]     |    256x192 | 5.5M   |   GTPT-S | 0.738  |[config]()|[log](https://huggingface.co/dayi212/RHFR/blob/main/train56/train.log)|[weight](https://huggingface.co/dayi212/RHFR/resolve/main/train56/model_best.pth)



## Refinement Module based on Parse Graph for Human Pose Estimation (RMPG, Previous Version)
> Using Transformer Attention

<p align="center">
  <img src="figs/method.jpg" alt="Design" width="48%">
</p>

<!-- <table border="0" cellspacing="0" cellpadding="0" align="center">
  <tr>
    <td width="48%">
      <img src="figs/feature_parse.jpg" alt="Overview" width="100%" />
    </td>
    <td width="4%"></td>
    <td width="48%">
      <img src="figs/method.jpg" alt="Design" width="100%" />
    </td>
  </tr>
</table> -->

# Main Results
## Results on COCO val2017 with detector having human AP of 56.4 on COCO val2017 dataset
| Method            | Input size | #Params | Backbone |    AP |config|log|weight|
|--------------------|------------|---------|--------|-------|----|----|-------|
| SWIN+RMPG<sub>G=[2,2]     |    256x192 | 93.8M   |   SWIN-B | 0.742  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_swin-b-p4-w7_8xb32-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1AJ2PS2jBPuLR6bQXJW222XRHnZqxYC_u/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1PZfY0krxFUGM87fL40lsz54sHPxpCbs_/view?usp=drive_link)
| Shufflenet+RMPG<sub>G=[2,2]     |    256x192 | 8.2M   |   Shufflenet_v2 | 0.629  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_shufflenetv2_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/11n4hrWGStz18wAPHcoDAjsaFqWbztawp/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1LOD5a3knNn3g9-U3jXiUKzO_UvnUkVQ9/view?usp=drive_link)
| MSPN+RMPG<sub>G=[2,2]     |    256x192 | 25.3M   |   MSPN_50  | 0.729  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_mspn50_8xb32-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1kJ6CKTzI4woKOlGlSLL6sLQJ1BoQgOGS/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1tIb3oaK2bMEoE5i7Zoq7kbbXRzugdoFX/view?usp=drive_link)
| RSN+RMPG<sub>G=[4,2]     |    256x192 | 19.5M   |   RSN_50  | 0.726  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_rsn50_8xb32-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1nQnGvwOvtpfDN8wbfKsskbyG-aM20Qq_/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1YC6G_PaNbKEvt3ibFni00OTfXemQJfkP/view?usp=drive_link)
| SimpleBaselines+RMPG<sub>G=[2,n]<sub>\|\|    |    256x192 | 35.9M   |   ResNet-50 | 0.726  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_3.py)|[log](https://drive.google.com/file/d/1HEpkMTPjh930xxuWEnZDGQsWpJosqOpL/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1QsXn-2VeXMa_vi38bmwOjM6CVt6NcD7B/view?usp=drive_link)
| SimpleBaselines+RMPG<sub>G=[2,2]     |    256x192 | 38.0M   |   ResNet-50 | 0.725  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1MB_xKSj3cfeqqgqNnBThH-TUw0Lj3B5n/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1EE320Ea5a9Yi3Ywpur1KPgElGSZ0vPnJ/view?usp=drive_link)
| SimpleBaselines+RMPG<sub>G=[4,4]     |    256x192 | 36.7M   |   ResNet-50 | 0.725  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1UwcplUZY2d29TEx3s-HNuI8MPp4_MsGf/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1CICPdzf_SoFlZTa191sVfD5GgJUQ_azU/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[2,4]     |    256x192 | 37.1M   |   ResNet-50 | 0.724  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1ZD8PlnVl6551nHcZRSfl-UcVwp6xCJMh/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1Gik6flsHdo63CNuWYvBoXhI2cB9BI0Ce/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[4,2]     |    256x192 | 36.7M   |   ResNet-50 | 0.726  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1NzBRjpjIpIgi9WSt0TopTsF1zbnm4buF/view?usp=drive_link)|[weight](https://drive.google.com/file/d/16LJNJE2qH2yczZ_Dyi1m24L8Pc_auQ6L/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[4,2]<sub>s |    256x192 | 36.7M   |   ResNet-50 | 0.728  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_s.py)|[log](https://drive.google.com/file/d/1ynjAq5eISgAf1Ly5pFGOSRIDa3hLAesP/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1dkiwX1DE4Bdhaj9DaSlIm33iTpkwCYa_/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[4,n]<sub>\|\| |    256x192 | 36.4M   |   ResNet-50 | 0.724  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_3.py)|[log](https://drive.google.com/file/d/1hPrcGJWPVEMr_12133rm1xhanAHZjplC/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1lGyHyiZH0OXEDIkVBZv1waAtJIeK_mLL/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[2,2,2]     |    256x192 | 37.6M   |   ResNet-50 | 0.723  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1YOcSQjXLBbnDIDiyGWkDlxPY_ibsU5L4/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1_Gdd-U-PqVAvxaG_8kQKpBKIWoVYtMAg/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[4,4,4]     |    256x192 | 37.8M   |   ResNet-50 | 0.723  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1iMVdztvdRyjJdTctiH429nEdWO2W74dY/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1Pih7vdEbB_JhAYh8fGRFXmA37g7tJiFI/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[2,2,n]<sub>\|\|     |    256x192 | 37.0M   |   ResNet-50 | 0.726  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_3.py)|[log](https://drive.google.com/file/d/1X7SET5_rVR5QHLIlcm-awXRN0loNUOSi/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1X7SET5_rVR5QHLIlcm-awXRN0loNUOSi/view?usp=drive_link) 
| SimpleBaselines+RMPG<sub>G=[2,2]     |    256x192 | 57.0M   |   ResNet-101 | 0.731  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_resnest101_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1SA_t5bFIMwwbexxlOl_KtTSXqiJtb4yW/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1KtBKTQaQZYwh7zjEl8ZvBOlC6OI0fwir/view?usp=drive_link)
| SimpleBaselines+RMPG<sub>G=[2,n]<sub>\|\|     |    256x192 | 54.9M   |   ResNet-101 | 0.732  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_resnest101_8xb64-210e_coco-256x192_3.py)|[log](https://drive.google.com/file/d/1HqhOYsTPHNQUTS0OxyC1vJ2eH9H4p7FW/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1NAIyu21-dC3HcTZx9ezfhczJSfBYsPVY/view?usp=drive_link)
| SimpleBaselines+RMPG<sub>G=[4,2]     |    256x192 | 55.7M   |   ResNet-101 | 0.734  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_resnest101_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/13VwdGmr-8Wo7Nsv26s4RKlSHhx7GNuPB/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1X7YAs3l_dTVrd28g1r3dDsuNOMYH9uX4/view?usp=drive_link)
| Hourglass+RMPG<sub>gp=[2,2]          |    256x256 | 98.0M   |   Hourglass52 | 0.740  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py)|[log](https://drive.google.com/file/d/12rsx3LSPalwE-DUFQUOXDO4UyskZeclg/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1SfRBxBQemHpi8rdD_QTnWWLxjiCj4Ll8/view?usp=drive_link)
| Hourglass+RMPG<sub>gp=[2,n]<sub>\|\|          |    256x256 | 96.7M   |   Hourglass52 | 0.736  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256_1.py)|[log](https://drive.google.com/file/d/1vTCEZjJjSCEB8X-Qs0VrM5uy8HROxYFg/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1xKtMu0Ff4M0H_JR36Ih-iQ28fVmw0PO6/view?usp=drive_link)
| Hourglass+RMPG<sub>G=[4,4]          |    256x256 | 97.6M   |   Hourglass52 | 0.738  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py)|[log](https://drive.google.com/file/d/1-6wW0IpbiwWFPp2fzmj7wWGH-drOpUSV/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1-L3bCw7BziB5fJZ7CEOrcobeP_Tpdev-/view?usp=drive_link)
| Hourglass+RMPG<sub>G=[4,2]          |    256x256 | 97.6M   |   Hourglass52 | 0.738  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py)|[log](https://drive.google.com/file/d/1GwRilA3GHHVUcDgbX8ix3iO5P-bECVAC/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1_ZGGEmZm92krh5xvCjIwZtLR8UKQNVTW/view?usp=drive_link)
| Hourglass+RMPG<sub>G=[2,2,2]          |    256x256 | 98.4M   |   Hourglass52 | 0.738  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hourglass52_8xb32-210e_coco-256x256.py)|[log](https://drive.google.com/file/d/1eq6mI8q2tbZOotk1E6ObgKALPqiOcdDe/view?usp=drive_link)|[weight](https://drive.google.com/file/d/16O6CE8ZNMPpb9vKGhYpyBA_JxK9bXmUb/view?usp=drive_link)
| ViTPose+RMPG<sub>G=[2,2]             |    256x192 | 117.9M   |   ViTPose-B| 0.761 |[config](RMPG_vitpose_based/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py)|[log](https://drive.google.com/file/d/13fMtpqVEYeoioFFzMbbOdvNaHPW6LFpd/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1VCoZ2ftyxJrnI2310OGkssWnFuZJ8lSq/view?usp=drive_link)
| ViTPose+RMPG<sub>G=[4,n]<sub>\|\|           |    256x192 | 106.5M   |   ViTPose-B| 0.761 |[config](RMPG_vitpose_based/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192_1.py)|[log](https://drive.google.com/file/d/1sEw_Z7EJwD_E7-_v-DAEcwxp_Kq6cbjy/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1mOujLTh2ysEw7reygGon8XBGmZyf-OLT/view?usp=drive_link)
| ViTPose+RMPG<sub>G=[4,4]             |    256x192 | 114.0M   |   ViTPose-B| 0.760 |[config](RMPG_vitpose_based/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py)|[log](https://drive.google.com/file/d/1nwcAfoEyZnVLecHHTuAWyhaiNrmB5Fdb/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1s_WXv3MJze8qOPr7XZg3UCKRJh7LYJkn/view?usp=drive_link)
| ViTPose+RMPG<sub>G=[4,2]             |    256x192 | 114.0M   |   ViTPose-B| 0.759 |[config](RMPG_vitpose_based/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py)|[log](https://drive.google.com/file/d/1dCwtxzWweEnymKf2cYirzMuEoCK1Q5nI/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1VyDugaM_Ts0dzAVoY3ZKcReV9SBnZjG0/view?usp=drive_link)
| ViTPose+RMPG<sub>G=[2,2,2]             |    256x192 | 121.8M   |   ViTPose-B| 0.760 |[config](RMPG_vitpose_based/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py)|[log](https://drive.google.com/file/d/1vywCUOLcQeY-N4psMwrv97SrW_dJTrZO/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1zub-sONsABkSV_G3jTiu0PBuJ3amgphs/view?usp=drive_link)

## Repeatablity experiments of RMPG on COCO val2017 with detector having human AP of 56.4 on COCO val2017 dataset
| Method            | Repeats| #Params | Backbone |    AP |config|log|weight|
|--------------------|------------|---------|--------|-------|----|----|-------|
| SimBa.+RMPG<sub>G=[2,2]     |  X1| 3.1M   |   ResNet-50 | 0.7246  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py)|[log](https://drive.google.com/file/d/1MB_xKSj3cfeqqgqNnBThH-TUw0Lj3B5n/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1EE320Ea5a9Yi3Ywpur1KPgElGSZ0vPnJ/view?usp=drive_link)
| SimBa.+RMPG<sub>G=[2,2]     |  X2| 4.8M   |   ResNet-50 | 0.7249  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_r.py)|[log](https://drive.google.com/file/d/1-bIJaCDZ52DvwUJ_zxfKUWKssLWSW42R/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1HshOjbTGiK2dALWoYFU9rk-L4Y6OayNy/view?usp=drive_link)
| SimBa.+RMPG<sub>G=[2,2]     |  X3| 7.2M   |   ResNet-50 | 0.7266  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_r.py)|[log](https://drive.google.com/file/d/1BnJy2GcjoUqjDiHWAOMkFs-MVu3E2Nez/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1aSLA3UZTz1aogKctoq8IUotlCVbHhqOH/view?usp=drive_link)
| SimBa.+RMPG<sub>G=[2,2]     |  X4| 9.6M   |   ResNet-50 | 0.7291  |[config](RMPG_mmpose_based/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192_r.py)|[log](https://drive.google.com/file/d/1mEYvnM2wlw71Icep_zCQss65hnk3dPAA/view?usp=drive_link)|[weight](https://drive.google.com/file/d/1I2nbjsBLCac_LDNRjt9ZS-twgBvAnbC9/view?usp=drive_link)


# Quick start
For installation and environment setup, Please refer to mmpose (https://github.com/open-mmlab/mmpose) and vitpose (https://github.com/ViTAE-Transformer/ViTPose)
## For the numbers and depth of parse graph, please modify:
```
# Number of child nodes of the root node 
G
# Depth of parse graph
ew
# Number of child nodes at different depths
G_list
```
The G, ew, G_list in the corresponding configuration file.

# Training and Testing
```
cd RMPG_mmpose_based/sh
nohup ./sh/train_coco_50.sh>out.log 2>&1 &
nohup ./sh/train_coco_101.sh>out.log 2>&1 &
nohup ./sh/train_hourglass.sh>out.log 2>&1 &
nohup ./sh/test.sh>out.log 2>&1 &
```
```
cd RMPG_vitpose_based/sh
nohup ./sh/train.sh>out.log 2>&1 &
nohup ./sh/test.sh>out.log 2>&1 &
```


# Citation
If you use our code or models in your research, please cite with:
```
@article{liu2025refinement,
  title={Refinement Module based on Parse Graph for Human Pose Estimation},
  author={Liu, Shibang and Xie, Xuemei},
  journal={arXiv preprint arXiv:2501.11069},
  year={2025}
}
```  
