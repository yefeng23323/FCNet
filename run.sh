EXP_NAME=2_3090_fc2048
SAVE_DIR=checkpoints/voc/${EXP_NAME}
# SAVE_DIR=checkpoints/voc
IMAGENET_PRETRAIN=/home/ubuntu/FSOD_DeFRCN/ImageNetPretrained/MSRA/R-101.pkl                            # <-- change it to you path
IMAGENET_PRETRAIN_TORCH=/home/ubuntu/FSOD_DeFRCN/ImageNetPretrained/torchvision/resnet101-5d3b4d8f.pth  # <-- change it to you path
SPLIT_ID=3

python3 tools/model_surgery.py --dataset voc --method remove                                    \
    --src-path ${SAVE_DIR}/defrcn_det_r101_base${SPLIT_ID}/model_final.pth                      \
    --save-dir ${SAVE_DIR}/defrcn_det_r101_base${SPLIT_ID}
BASE_WEIGHT=${SAVE_DIR}/defrcn_det_r101_base${SPLIT_ID}/model_reset_remove.pth

for repeat_id in 23
do
    for shot in 1 # if final, 10 -> 1 2 3 5 10
    do 
        for seed in 0
        do
            python3 tools/create_config.py --dataset voc --config_root configs/voc \
                    --shot ${shot} --seed ${seed} --setting 'fsod' --split ${SPLIT_ID}
            CONFIG_PATH=configs/voc/defrcn_fsod_r101_novel${SPLIT_ID}_${shot}shot_seed${seed}.yaml
            OUTPUT_DIR=${SAVE_DIR}/defrcn_fsod_r101_novel${SPLIT_ID}/fsrw-like/${shot}shot_seed${seed}_repeat${repeat_id}
            BASE_PROTOTYPE=${SAVE_DIR}/defrcn_det_r101_base${SPLIT_ID}
            python3 main.py --num-gpus 2 --config-file ${CONFIG_PATH}                          \
                    --opts MODEL.WEIGHTS ${BASE_WEIGHT} OUTPUT_DIR ${OUTPUT_DIR}                   \
                        TEST.PCB_MODELPATH ${IMAGENET_PRETRAIN_TORCH} BASE_PROTOTYPE ${BASE_PROTOTYPE}
            rm ${CONFIG_PATH}
            # rm ${OUTPUT_DIR}/model_final.pth
        done
    done
done

# # COCO
# EXPNAME=2_3090
# SAVEDIR=checkpoints/coco/${EXPNAME}
# IMAGENET_PRETRAIN=/home/ubuntu/FSOD_DeFRCN/ImageNetPretrained/MSRA/R-101.pkl                      # <-- change it to you path
# IMAGENET_PRETRAIN_TORCH=/home/ubuntu/FSOD_DeFRCN/ImageNetPretrained/torchvision/resnet101-5d3b4d8f.pth  # <-- change it to you path

# python3 tools/model_surgery.py --dataset coco --method remove                         \
#     --src-path ${SAVEDIR}/defrcn_det_r101_base/model_final.pth                        \
#     --save-dir ${SAVEDIR}/defrcn_det_r101_base
# BASE_WEIGHT=${SAVEDIR}/defrcn_det_r101_base/model_reset_remove.pth

# for repeat_id in 5
# do
#     for shot in 10 30
#     do
#         for seed in 0
#         do
#             python3 tools/create_config.py --dataset coco14 --config_root configs/coco \
#                 --shot ${shot} --seed ${seed} --setting 'fsod'
#             CONFIG_PATH=configs/coco/defrcn_fsod_r101_novel_${shot}shot_seed${seed}.yaml
#             OUTPUT_DIR=${SAVEDIR}/defrcn_fsod_r101_novel/fsrw-like/${shot}shot_seed${seed}_repeat${repeat_id}
#             BASE_PROTOTYPE=${SAVEDIR}/defrcn_det_r101_base
#             python3 main.py --num-gpus 2 --config-file ${CONFIG_PATH}                  \
#                 --opts MODEL.WEIGHTS ${BASE_WEIGHT} OUTPUT_DIR ${OUTPUT_DIR}           \
#                        TEST.PCB_MODELPATH ${IMAGENET_PRETRAIN_TORCH} BASE_PROTOTYPE ${BASE_PROTOTYPE}
#             rm ${CONFIG_PATH}
#             # rm ${OUTPUT_DIR}/model_final.pth
#         done
#     done
# done


