"""Freeze all GURU policy checkpoints and construct one common pass@8 matrix."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from guru_passk.config import ROOT,FAMILIES,METHODS,BENCHMARKS
from guru_passk.queue import initialize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,choices=[8,16],default=8)
    args=parser.parse_args()
    if (ROOT/'manifest.json').exists():
        raise SystemExit('Evaluation plan already exists; refusing to change frozen checkpoints')
    from transformers import AutoConfig,AutoTokenizer,GenerationConfig
    ROOT.mkdir(parents=True,exist_ok=True)
    for name in ['completions','scored','prepared']:
        (ROOT/name).mkdir(mode=0o700,exist_ok=True)
    sources={name:Path('runs/guru_external_eval/prepared')/(name+'.jsonl') for name in BENCHMARKS if name!='guru'}
    guru=Path('runs/guru_1p5b/prepared/test_4k.jsonl')
    source_rows={name:[json.loads(line) for line in path.open()] for name,path in sources.items()}
    source_rows['guru']=[json.loads(line) for line in guru.open() if json.loads(line)['domain']!='science']
    normalized={}
    for benchmark,rows in source_rows.items():
        normalized[benchmark]=[]
        for index,row in enumerate(rows):
            if benchmark=='guru':
                item={'index':index,'question_id':row['id'],'benchmark':benchmark,'domain':row['domain'],
                      'messages':[{'role':'user','content':row['prompt']}],
                      'data_source':row['data_source'],'gold':row['ground_truth'],'extra_info':row['extra_info'],
                      'score_full_response':True}
            else:
                item={'index':row['index'],'question_id':f'{benchmark}:{row["index"]}',
                      'benchmark':benchmark,'domain':benchmark,'messages':row['prompt'],
                      'data_source':row['data_source'],'gold':row['gold'],'extra_info':row['extra_info'],
                      'score_full_response':False}
            normalized[benchmark].append(item)
        assert len({row['index'] for row in normalized[benchmark]})==len(rows)
    manifest={'samples':args.samples,'reported_k':[1,2,4,8] if args.samples==8 else [1,2,4,8,16],
              'temperature':.6,'top_p':.95,'seed':20261215,'question_chunk_size':8,
              'benchmarks':BENCHMARKS,'families':{},'policies':{},'excluded':[],
              'scope':'All retained final GURU policies plus starting-model controls; science excluded from held-out GURU.',
              'notes':['Phi separate critic is only a 5M checkpoint; explicitly retain that label.',
                       'Sampled pass@k is distinct from prior greedy accuracy and sampled average accuracy.',
                       'Qwen families use learned EAGLE-3; other families use model-free n-gram drafting.',
                       'Compressed completions and frozen evaluation records are retained on scratch; reusable model caches may reside under /tmp.'],
              'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [guru,*sources.values()]}}
    question_indices={}
    for family,settings in FAMILIES.items():
        tokenizer=AutoTokenizer.from_pretrained(settings['model'],revision=settings['revision'],local_files_only=True)
        if tokenizer.chat_template:
            tokenizer.chat_template=re.sub(r'''strftime_now\(['"]%d %B %Y['"]\)''','"20 November 2026"',tokenizer.chat_template)
        config=AutoConfig.from_pretrained(settings['model'],revision=settings['revision'],local_files_only=True)
        context=config.max_position_embeddings
        try:
            generation=GenerationConfig.from_pretrained(settings['model'],revision=settings['revision'],local_files_only=True)
        except OSError:
            generation=GenerationConfig.from_model_config(config)
        eos=generation.eos_token_id or tokenizer.eos_token_id
        eos=[eos] if isinstance(eos,int) else eos
        family_config={**settings,'context_limit':context,'stop_token_ids':eos,
                       'chat_template_sha256':hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()}
        directory=ROOT/'prepared'/family;directory.mkdir(parents=True,exist_ok=True)
        maximum=0
        for benchmark,rows in normalized.items():
            valid=[]
            with (directory/(benchmark+'.jsonl')).open('w') as handle:
                for row in rows:
                    ids=tokenizer.encode(tokenizer.apply_chat_template(row['messages'],tokenize=False,
                        add_generation_prompt=True,enable_thinking=True),add_special_tokens=False)
                    if len(ids)+settings['response_cap']>context:
                        manifest['excluded'].append({'family':family,'benchmark':benchmark,'index':row['index'],
                                                    'reason':'native_context_limit','prompt_tokens':len(ids)})
                        continue
                    handle.write(json.dumps({**row,'prompt_ids':ids},ensure_ascii=False)+'\n')
                    valid.append(row['index']);maximum=max(maximum,len(ids))
            question_indices[family,benchmark]=valid
        family_config['max_model_len']=maximum+settings['response_cap']
        manifest['families'][family]=family_config
        for method in METHODS:
            if method=='base':
                step=tokens=0;adapter=None
            else:
                directory=Path(settings['training_root'])/method/'seed-42'
                path=directory/'resume_meta.json'
                if not path.exists():continue
                meta=json.loads(path.read_text());step=meta['step'];tokens=meta['tokens']
                adapter=str((directory/f'checkpoint-{step}').resolve())
                if not Path(adapter,'adapter_model.safetensors').is_file():
                    raise FileNotFoundError(adapter)
            policy=f'{family}--{method}'
            manifest['policies'][policy]={'family':family,'method':method,'adapter':adapter,
                                           'checkpoint_step':step,'training_tokens':tokens}
        print('Prepared',family,'context',family_config['max_model_len'],flush=True)
    tasks=[]
    max_chunks=max((len(v)+7)//8 for v in question_indices.values())
    for chunk in range(max_chunks):
        for benchmark in BENCHMARKS:
            for method in METHODS:
                for family in FAMILIES:
                    policy=f'{family}--{method}'
                    if policy not in manifest['policies']:continue
                    indices=question_indices[family,benchmark][chunk*8:chunk*8+8]
                    if indices:
                        identity=f'{policy}:{benchmark}:{chunk}'
                        tasks.append({'id':hashlib.sha256(identity.encode()).hexdigest()[:20],
                                      'policy':policy,'family':family,'benchmark':benchmark,'indices':indices})
    initialize(tasks)
    manifest['policies_count']=len(manifest['policies']);manifest['task_count']=len(tasks)
    manifest['planned_completions']=sum(len(t['indices'])*args.samples for t in tasks)
    manifest['expected_questions']={f'{family}:{benchmark}':len(indices) for (family,benchmark),indices in question_indices.items()}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({key:manifest[key] for key in ['policies_count','task_count','planned_completions']},indent=2))


if __name__=='__main__':main()
