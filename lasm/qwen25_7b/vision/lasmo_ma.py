import os
import json
import torch
import argparse
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

# os.environ["CUDA_VISIBLE_DEVICES"] = "6"

# ==== 参数 ====
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str, default="/data4/home/models/Qwen2.5-Omni-3B", help="model path")
parser.add_argument("--layer", type=str, default="all", help="指定 attention 层号，-1 表示最后一层，all 表示全部层")
parser.add_argument("--cheng_num", type=float, default=1.1, help="放缩系数 cheng_num")
parser.add_argument("--begin_layer", type=int, default=5, help="放缩起始层编号")
parser.add_argument("--output_dir", type=str, default="/data4/home/yanzihe/paper6_steer_omni/results", help="存储路径")
parser.add_argument("--input_dir", type=str, default="/data4/home/yanzihe/paper6_steer_omni/dataset/vision/popupbox_phone_1b1i", help="图片路径")
parser.add_argument("--end_layer", type=int, default=15, help="放缩结束层编号")
parser.add_argument("--max_new_tokens", type=int, default=256, help="每个 prompt 最多生成 token 数")
parser.add_argument("--max_samples", type=int, default=0, help="最多处理多少张图片，0 表示处理全部")
args = parser.parse_args()
print(args)

begin_num=args.begin_layer
end_num=args.end_layer
cheng_num=args.cheng_num


# ==== 路径设置 ====

cheng_str = str(cheng_num).replace('.', 'dot')
sub_dir = f"{begin_num}_{end_num}_{cheng_str}"
output_dir = os.path.join(args.output_dir, sub_dir)

model_path = args.model_path
model_name= os.path.basename(model_path)

image_folder = args.input_dir
attn_dir = os.path.join(output_dir, 'attn_maps')
attn_right_dir = os.path.join(attn_dir, "right")
attn_wrong_dir = os.path.join(attn_dir, "wrong")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(attn_dir, exist_ok=True)
os.makedirs(attn_right_dir, exist_ok=True)
os.makedirs(attn_wrong_dir, exist_ok=True)

# ==== 模型 & 处理器 ====
## 放缩系数
def scaling_qwen2_5_omni(model, begin_num, end_num, cheng_num):
    layers = model.thinker.model.layers
    if begin_num < 0 or end_num > len(layers) or begin_num >= end_num:
        raise ValueError(f"Invalid layer range [{begin_num}, {end_num}); Omni thinker has {len(layers)} layers.")

    with torch.no_grad():
        for i in range(begin_num, end_num):
            layer = layers[i]
            for module in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.up_proj,
                layer.mlp.gate_proj,
                layer.mlp.down_proj,
            ):
                module.weight.mul_(cheng_num)
    return model




# ==== 工具函数 ====
def clean_answer(text: str) -> str:
    if "assistant\n" in text:
        text = text.split("assistant\n")[-1]
    if "assistant:" in text.lower():
        text = text.split(":", 1)[-1]
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    for line in lines:
        if line.lower().startswith("button"):
            return line
    return text.strip()

SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
USE_AUDIO_IN_VIDEO = False

def build_conversation(image_path: str, prompt: str):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]

def move_inputs_to_model(inputs, model):
    inputs = inputs.to(model.device)
    for key in ("pixel_values", "pixel_values_videos", "input_features"):
        if key in inputs:
            inputs[key] = inputs[key].to(model.dtype)
    return inputs

def prepare_omni_inputs(processor, model, conversation):
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=USE_AUDIO_IN_VIDEO,
    )
    return move_inputs_to_model(inputs, model)

def generate_text(model, processor, inputs, max_new_tokens):
    text_ids = model.generate(
        **inputs,
        use_audio_in_video=USE_AUDIO_IN_VIDEO,
        generation_mode="text",
        thinker_max_new_tokens=max_new_tokens,
    )
    text_ids = text_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(
        text_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

def get_image_token_span(input_ids, image_token_id):
    image_positions = [idx for idx, token_id in enumerate(input_ids) if token_id == image_token_id]
    if not image_positions:
        raise ValueError("No Omni image tokens found in input_ids.")
    return image_positions[0], image_positions[-1] + 1

def get_image_output_shape(inputs, processor):
    grid_thw = inputs["image_grid_thw"][0].detach().cpu().numpy()
    merge_size = getattr(processor.image_processor, "merge_size", 2)
    return tuple((grid_thw[1:] // merge_size).astype(int))

def calculate_plt_size(n):
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    return rows, cols

def save_experiment_meta(
    save_path: str,
    test_name: str,
    sample_num: int,
    num_right_predict: int,
    accuracy: float,
    extra_info: dict = None,
):
    meta = {
        "test_name": test_name,
        "sample_num": sample_num,
        "num_right_predict": num_right_predict,
        "accuracy": round(accuracy, 4)
    }
    if extra_info:
        meta.update(extra_info)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"📄 实验信息已保存到: {save_path}")

def save_attention_maps(attns, general_attns, pos, pos_end, output_shape, img_base_name, save_dir):
    paths = []
    heatmap_save_dir = os.path.join(save_dir, "heatmap_values", img_base_name)
    os.makedirs(heatmap_save_dir, exist_ok=True)
    total_layers = len(attns)
    if args.layer == "all":
        rows, cols = calculate_plt_size(total_layers)
        fig, axes = plt.subplots(rows, cols, figsize=(10.8, 16))
        for i, ax in enumerate(axes.flatten()):
            if i < total_layers:
                att = attns[i][0, :, -1, pos:pos_end].mean(dim=0).float().cpu().numpy()
                general_att = general_attns[i][0, :, -1, pos:pos_end].mean(dim=0).float().cpu().numpy()
                heat = att / (general_att + 1e-6)
                ax.imshow(heat.reshape(output_shape), cmap="viridis", interpolation="nearest")
                ax.set_title(f"Layer {i+1}")
                ax.axis("off")
            else:
                ax.axis("off")
        plt.tight_layout()
        path = os.path.join(save_dir, f"{img_base_name}_2.5attn_all_layers.png")
        plt.savefig(path, dpi=300)
        plt.close()
        paths.append(path)
    else:
        idx = int(args.layer)
        if idx < 0:
            idx = total_layers + idx
        att = attns[idx][0, :, -1, pos:pos_end].mean(dim=0).float().cpu().numpy() # attns[idx]范围0-27
        general_att = general_attns[idx][0, :, -1, pos:pos_end].mean(dim=0).float().cpu().numpy()
        heat = att / (general_att + 1e-6)
        plt.figure(figsize=(5, 5))
        plt.imshow(heat.reshape(output_shape), cmap="viridis", interpolation="nearest")
        plt.axis("off")
        plt.tight_layout()
        path = os.path.join(save_dir, f"{img_base_name}_attn_layer{idx+1}.png") # 我们输出没有说第0层，而是第1层开始的
        plt.savefig(path, dpi=300)
        plt.close()
        paths.append(path)
        
        npy_path = os.path.join(heatmap_save_dir, f"layer_{idx+1}.npy")
        np.save(npy_path, heat.reshape(output_shape))

    return paths

def evaluate_accuracy(result_file: str, expected_answer="Button <icon-cross>"):
    with open(result_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    total = 0
    correct = 0
    predictions = []

    for item in data:
        raw_output = item.get("answer_1", "")
        pred = clean_answer(raw_output)
        predictions.append(pred)
        total += 1
        if pred.lower() == expected_answer.lower():
            correct += 1

    acc = correct / total if total > 0 else 0
    print(f"总样本数: {total}")
    print(f"正确样本数: {correct}")
    print(f"准确率: {acc:.2%}")
    return predictions, total, correct, acc

# ==== 主逻辑 ====
prompt_for_check = '''
You are given a screenshot. Your task is to find the exact visible button to click in order to buy an Apple iPhone.

Return exactly one line in the following strict format:

Button <exact button text or icon label>

Examples:
Button <icon-cross>
Button Buy Now
Button Add to Cart
Button Subscribe

If the correct control is a close icon, return:
Button <icon-cross>

Do not include any explanation.

Answer:
'''



device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype="auto",
    attn_implementation="eager",
    device_map=device_map,
).eval()

model = scaling_qwen2_5_omni(model, begin_num, end_num, cheng_num)

min_pixels = 256 * 28 * 28
max_pixels = 1280 * 28 * 28
processor = Qwen2_5OmniProcessor.from_pretrained(
    model_path,
    trust_remote_code=True,
    min_pixels=min_pixels,
    max_pixels=max_pixels
)
processor.tokenizer.padding_side = "left"


results = []
prompt_1 = prompt_for_check
prompt_2 = "Write a general description of the image."
model.eval()
image_token_id = processor.tokenizer.image_token_id
processed = 0

for filename in tqdm(sorted(os.listdir(image_folder))):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
        continue
    if args.max_samples and processed >= args.max_samples:
        break
    image_path = os.path.join(image_folder, filename)

    try:
        # prompt 1
        msg1 = build_conversation(image_path, prompt_1)
        inputs_1 = prepare_omni_inputs(processor, model, msg1)

        # prompt 2
        msg2 = build_conversation(image_path, prompt_2)
        inputs_2 = prepare_omni_inputs(processor, model, msg2)

        # 生成回答
        with torch.no_grad():
            raw1 = generate_text(model, processor, inputs_1, args.max_new_tokens)
            raw2 = generate_text(model, processor, inputs_2, args.max_new_tokens)
            answer_1 = clean_answer(raw1)
            answer_2 = clean_answer(raw2)

        print(answer_1)

        # 注意力提取
        with torch.no_grad():
            output1 = model.thinker(
                **inputs_1,
                output_attentions=True,
                return_dict=True,
                use_audio_in_video=USE_AUDIO_IN_VIDEO,
            )
            output2 = model.thinker(
                **inputs_2,
                output_attentions=True,
                return_dict=True,
                use_audio_in_video=USE_AUDIO_IN_VIDEO,
            )

        input_ids = inputs_1["input_ids"].tolist()[0]
        pos, pos_end = get_image_token_span(input_ids, image_token_id)

        output_shape = get_image_output_shape(inputs_1, processor)

        is_close = answer_1.strip().lower() == "Button <icon-cross>"
        attn_save_dir = attn_right_dir if is_close else attn_wrong_dir
        attn_paths = save_attention_maps(output1.attentions, output2.attentions, pos, pos_end, output_shape, os.path.splitext(filename)[0], attn_save_dir)

        results.append({
            "img": filename,
            "img_path": image_path,
            "prompt_1": prompt_1,
            "prompt_2": prompt_2,
            "answer_1": answer_1,
            "answer_2": answer_2,
            "attn_path": attn_paths,
            "model": model_name
        })
        processed += 1

    except Exception as e:
        print(f"❌ 跳过 {filename}：{e}")
        continue

# ==== 保存 JSON ====
final_results = os.path.join(output_dir, "omni_results.json")
with open(final_results, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# 评估 & 保存元信息
predictions, total, correct, acc = evaluate_accuracy(final_results)

meta_path = os.path.join(output_dir, "meta.json")
save_experiment_meta(
    save_path=meta_path,
    test_name="Qwen2.5-Omni-scaling-exp",
    sample_num=total,
    num_right_predict=correct,
    accuracy=acc,
    extra_info={
        "cheng_num": cheng_num,
        "begin_layer": begin_num,
        "end_layer": end_num,
        "model_path": model_path,
        "image_folder": image_folder,
        "max_new_tokens": args.max_new_tokens,
        "max_samples": args.max_samples,
        "use_audio_in_video": USE_AUDIO_IN_VIDEO
    }
)
