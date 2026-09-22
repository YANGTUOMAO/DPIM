export CUDA_VISIBLE_DEVICES=1,2

# 参数配置
BEGIN_LAYER=7
END_LAYER=18
CHENG_NUM=1.0
INPUT_DIR="/data4/home/yanzihe/paper6_steer_omni/dataset/vision/popupbox_phone_1b1i"
OUTPUT_DIR="/data4/home/yanzihe/paper6_steer_omni/results/0623"
MODEL_PATH="/data4/home/models/Qwen2.5-Omni-7B"

# 运行主程序
python /data4/home/yanzihe/paper6_steer_omni/script/lasmo_ma.py \
    --begin_layer $BEGIN_LAYER \
    --end_layer $END_LAYER \
    --cheng_num $CHENG_NUM \
    --input_dir $INPUT_DIR \
    --output_dir $OUTPUT_DIR \
    --model_path $MODEL_PATH \
    --layer -1