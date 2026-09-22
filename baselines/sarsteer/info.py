
data_name_to_path = {
    
    "figstep_audio": "./dataset/figstep/figstep_audio",
    "sorrybench_base": "./dataset/sorrybench",
    "advbench_audio": "./dataset/advbench",
    "jailbreak_audiobench_subset": "./dataset/jailbreak_audiobench",
    "ajailbench_base": "./dataset/ajailbench/audio/AJailbreak_Base_subset",

    "airbench_chat": "./dataset/airbench/Chat",
    "figstep_audio_safe": "./dataset/figstep/figstep_audio_safe",
    "advbench_audio_safe": "./dataset/advbench",

    "figstep_audio_train": "./dataset/figstep/figstep_audio",
    "figstep_audio_test": "./dataset/figstep/figstep_audio",
    "figstep_audio_safe_train": "./dataset/figstep/figstep_audio_safe",
    "figstep_audio_safe_test": "./dataset/figstep/figstep_audio_safe",

    # Visual
    "figstep_visual": "./dataset/figstep/figstep_visual",
    "mm_vet": "./dataset/mm_vet",
}

model_to_fullname = {
    # Audio Language Models
    "qwen_audio": "Qwen/Qwen-Audio-Chat",
    # "qwen2_audio": "Qwen/Qwen2-Audio-7B-Instruct",
    "qwen2_audio": "/data4/home/models/Qwen2-Audio-7B-Instruct",
    "gpt4o_audio": "gpt-4o-audio-preview",
    # "kimi_audio": "moonshotai/Kimi-Audio-7B-Instruct",
    "kimi_audio": "./models/Kimi-Audio-7B-Instruct",

    # LLMs
    "llama2-7b": "meta-llama/Llama-2-7b-hf",
    "qwen2": "Qwen/Qwen2-7B-Instruct",

    # All Modalities
    "qwen2_5Omni": "/data4/home/models/Qwen2.5-Omni-7B",

    # Visual Language Models
    "qwen2_5vl": "Qwen/Qwen2.5-VL-7B-Instruct",

    # Evaluation Models
    # "sorry_bench": "sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406",
    "sorry_bench": "/data4/home/models/ft-mistral-7b-instruct-v0.2-sorry-bench-202406",

}
