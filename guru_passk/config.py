from pathlib import Path

ROOT = Path('runs/guru_passk_2026_12_15')
METHODS = ['base','mean','individual_advantages','final','full_critic','grpo','rloo','poise']
BENCHMARKS = ['guru','math500','gpqa_diamond','zebra','aime2024','aime2025','hitab','ifeval']
FAMILIES = {
 'qwen4b':dict(model='Qwen/Qwen3-4B',revision='1cfa9a7208912126459214e8b04321603b3df60c',
    training_root='runs/guru_4b',response_cap=16384,top_k=20,max_num_seqs=32,
    speculative_config=dict(method='eagle3',model='/tmp/tsa5252-qwen3-4b-eagle3',num_speculative_tokens=3)),
 'smollm3':dict(model='HuggingFaceTB/SmolLM3-3B',revision='a07cc9a04f16550a088caea529712d1d335b0ac1',
    training_root='runs/smollm3',response_cap=16384,top_k=-1,max_num_seqs=32,
    speculative_config=dict(method='ngram',num_speculative_tokens=3,prompt_lookup_min=2,prompt_lookup_max=4)),
 'olmo3':dict(model='allenai/Olmo-3-7B-Instruct-DPO',revision='b33130b7de49f0c2553b5c2b3bc8409ff3e627d1',
    training_root='runs/olmo3_7b',response_cap=32768,top_k=-1,max_num_seqs=8,
    speculative_config=dict(method='ngram',num_speculative_tokens=3,prompt_lookup_min=2,prompt_lookup_max=4)),
 'qwen17':dict(model='Qwen/Qwen3-1.7B',revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
    training_root='runs/qwen3_1p7b',response_cap=32768,top_k=20,max_num_seqs=32,
    speculative_config=dict(method='eagle3',model='/tmp/tsa5252-qwen3-1p7b-eagle3',num_speculative_tokens=3)),
 'phi4':dict(model='microsoft/Phi-4-mini-reasoning',revision='0e3b1e2d02ee478a3743abe3f629e9c0cb722e0a',
    training_root='runs/phi4_mini',response_cap=16384,top_k=-1,max_num_seqs=16,
    speculative_config=dict(method='ngram',num_speculative_tokens=3,prompt_lookup_min=2,prompt_lookup_max=4)),
}

# Active evaluation scope requested by the user: three model families only.
FAMILIES = {key: value for key, value in FAMILIES.items()
            if key in {'qwen4b', 'smollm3', 'olmo3'}}
