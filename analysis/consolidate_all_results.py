"""Rebuild a provenance-preserving inventory of saved research evaluations."""
from pathlib import Path
import json,csv,re,datetime,collections,argparse,os
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root',type=Path,default=Path('.'),help='Root containing the saved runs directory')
parser.add_argument('--output-dir',type=Path,default=Path('results')/('consolidated_'+datetime.date.today().isoformat()))
args=parser.parse_args()
os.chdir(args.source_root)
OUT=args.output_dir;OUT.mkdir(parents=True,exist_ok=True)
REG=[
 ('GURU_Qwen3_4B','GURU (science excluded)','Qwen/Qwen3-4B','runs/guru_4b',['evaluation'],'main'),
 ('GURU_Qwen3_4B','GURU (science excluded)','Qwen/Qwen3-4B','runs/guru_external_eval',['greedy','poise'],'external'),
 ('GURU_SmolLM3_3B','GURU (science excluded)','HuggingFaceTB/SmolLM3-3B','runs/smollm3',['evaluation','external_eval'],'main'),
 ('GURU_OLMo3_7B','GURU (science excluded)','allenai/Olmo-3-7B-Instruct-DPO','runs/olmo3_7b',['evaluation','evaluation_greedy','external_eval'],'main'),
 ('GURU_Qwen3_1p7B','GURU (science excluded)','Qwen/Qwen3-1.7B','runs/qwen3_1p7b',['evaluation','evaluation_greedy','external_eval'],'main'),
 ('GURU_Phi4_mini','GURU (science excluded)','microsoft/Phi-4-mini-reasoning','runs/phi4_mini',['evaluation','external_eval'],'main'),
 ('DAPO_Qwen3_4B_Base','DAPO-Math-17K','Qwen/Qwen3-4B-Base','runs/dapo_qwen3_4b_base',['evaluation'],'main'),
 ('DeepMath_Qwen3_4B_Base','DeepMath-103K (10,000 training-problem subset)','Qwen/Qwen3-4B-Base','runs/deepmath_qwen3_4b_base',['evaluation'],'main'),
 ('IFRLVR_Qwen3_4B','IF-RLVR','Qwen/Qwen3-4B','runs/ifrlvr_qwen4b',['evaluation'],'main'),
 ('DeepScaleR_Qwen25_Base','DeepScaleR (pilot subset)','Qwen/Qwen2.5-Math-1.5B','runs/base_rlvr',['evaluation'],'legacy'),
 ('DeepScaleR_Qwen25_Instruct_40M','DeepScaleR (pilot subset), 40M-token full fine-tuning','Qwen/Qwen2.5-Math-1.5B-Instruct','runs/viability_fast2',['evaluation'],'legacy'),
 ('POLARIS_Qwen3_Base','POLARIS (pilot subset)','Qwen/Qwen3-4B-Base','runs/polaris_4b',['evaluation'],'legacy'),
]
METHODS={'final_single':'final','multilayer_all':'mean','multilayer_mean':'mean','multilayer':'mean','trivial_loo':'trivial_loo'}
LABELS={'base':'Starting model','mean':'Mean MLC','individual_advantages':'Independent MLC','final':'Final-head PPO','final_ensemble':'Final-layer ensemble','full_critic':'Separate-critic PPO','rloo':'RLOO','grpo':'GRPO','poise':'POISE adaptation','trivial_loo':'Trivial LOO','trivial':'Trivial baseline'}
rows=[];source_index={};runtime_cache={}

def load(p):return json.loads(Path(p).read_text())
def step_of(p,d):
 if 'checkpoint_step' in d:return int(d['checkpoint_step'])
 x=re.search(r'/step-(\d+)',str(p)) or re.search(r'checkpoint-(\d+)',str(d.get('model','')))
 return int(x[1]) if x else 0

def runtime(runroot,method,seed):
 key=(str(runroot),method,seed)
 if key in runtime_cache:return runtime_cache[key]
 root=Path(runroot)
 if str(root)=='runs/guru_external_eval':root=Path('runs/guru_4b')
 dirs=[root/method/f'seed-{seed}',root/method]
 meta=None;tokens={}
 for directory in dirs:
  p=directory/'resume_meta.json'
  if p.exists():meta=load(p);tokens[meta['step']]=meta['tokens'];break
 for directory in dirs:
  for p in directory.glob('metrics*.jsonl'):
   for line in p.open():
    try:
     x=json.loads(line)
     if 'step' in x and 'generated_tokens' in x:tokens[x['step']]=x['generated_tokens']
    except (ValueError,KeyError):pass
 result={'meta':meta,'tokens':tokens};runtime_cache[key]=result;return result

def base_record(p,d,cohort,dataset,model,root,method=None):
 path=str(p);method=method or d.get('method')
 if not method:
  rel=p.relative_to(root).parts
  for candidate in ['base','mean','individual_advantages','final_single','final_ensemble','final','full_critic','multilayer_all','multilayer','grpo','rloo','poise','trivial_loo','trivial']:
   if candidate in rel:method=candidate;break
 method=method or 'unknown';canonical=METHODS.get(method,method);step=step_of(p,d)
 seed_match=re.search(r'/seed-(\d+)/',path);seed=int(seed_match[1]) if seed_match else (None if canonical=='base' else 42)
 rt=runtime(root,method,seed or 42);tokens=d.get('training_tokens',rt['tokens'].get(step,''))
 if canonical=='base':tokens=0;step=0
 protocol=d.get('protocol',d.get('decoding',d.get('decode','')))
 if not protocol:
  protocol='greedy' if '/greedy/' in path or '/evaluation_greedy/' in path else ''
 reported_protocol=protocol
 if cohort=='GURU_Qwen3_1p7B' and protocol=='sampled' and d.get('temperature')==0.6 and d.get('top_p')==0.95 and d.get('top_k')==20:
  protocol='recommended'
 temperature=d.get('temperature',0 if protocol=='greedy' else '')
 cap=d.get('max_response_tokens',d.get('max_completion_tokens',d.get('max_tokens',d.get('max_new_tokens',''))))
 notes=d.get('note','')
 if canonical=='poise':notes+=' Matched PCA/ridge cross-rollout adaptation; not a claim of exact official POISE reproduction.'
 if cohort=='GURU_Qwen3_4B' and protocol=='poise':notes+=' Sampled external protocol uses 8K cap; greedy protocol uses 16K. AIME2025 uses 32 samples/question.'
 if cohort.startswith('GURU_'):notes+=' GURU held-out set excludes science (193 problems); external benchmarks are separate.'
 if cohort=='GURU_Phi4_mini' and canonical=='full_critic':notes+=' Separate-critic training stopped around 5M; not a 10M comparison.'
 return {'cohort':cohort,'training_dataset':dataset,'model':model,'method':canonical,'method_label':LABELS.get(canonical,canonical),'training_seed':seed,'checkpoint_step':step,'training_tokens':tokens,'protocol':protocol,'reported_protocol':reported_protocol,'temperature':temperature,'top_p':d.get('top_p',''),'top_k':d.get('top_k',''),'response_cap':cap,'benchmark':'','metric':'','value':'','percent':'','correct':'','evaluated_samples':'','questions':'','samples_per_question':'','truncated':'','errors':'','status':'complete','notes':notes.strip(),'source':path}

def emit(base,benchmark,metric,value,n=None,correct=None,questions=None,truncated=None,errors=None,status='complete'):
 if value is None:return
 x={**base,'benchmark':benchmark,'metric':metric,'value':float(value),'percent':100*float(value),'correct':correct if correct is not None else '', 'evaluated_samples':n if n is not None else '', 'questions':questions if questions is not None else n if n is not None else '', 'truncated':truncated if truncated is not None else '', 'errors':errors if errors is not None else '', 'status':status}
 q=x['questions'];x['samples_per_question']=n/q if n and q else ''
 rows.append(x)

def parse_file(p,cohort,dataset,model,root):
 d=load(p);source_index[str(p)]={'source':str(p),'cohort':cohort,'kind':'evaluation','recognized':True}
 base=base_record(p,d,cohort,dataset,model,root)
 if 'domains' in d:
  domains=d['domains'];total=sum(v['count'] for v in domains.values());correct=sum(v.get('exact_success',0) for v in domains.values());reward=sum(v.get('reward_sum',v.get('mean_reward',0)*v['count']) for v in domains.values());trunc=sum(v.get('truncated',0) for v in domains.values());errors=sum(v.get('errors',0) for v in domains.values())
  status='complete' if total==193 else 'partial'
  emit(base,'guru','exact_accuracy',correct/total,total,correct,truncated=trunc,errors=errors,status=status)
  emit(base,'guru','mean_reward',reward/total,total,truncated=trunc,errors=errors,status=status)
  for name,v in domains.items():
   n=v['count'];emit(base,'guru_'+name,'exact_accuracy',v.get('exact_success',0)/n,n,v.get('exact_success'),truncated=v.get('truncated'),errors=v.get('errors'))
   emit(base,'guru_'+name,'mean_reward',v.get('reward_sum',v.get('mean_reward',0)*n)/n,n,truncated=v.get('truncated'),errors=v.get('errors'))
 elif 'benchmarks' in d:
  for name,v in d['benchmarks'].items():
   n=v.get('samples',v.get('scored',v.get('total')));q=v.get('questions',v.get('total',n));correct=v.get('exact_successes',v.get('correct'))
   accuracy=v.get('exact_accuracy',v.get('accuracy',correct/n if correct is not None and n else None))
   status='invalid' if v.get('score_valid') is False else 'partial' if v.get('total',n)>n else 'complete'
   if 'scoreable subset' in base['notes']:status='complete_subset'
   emit(base,name,'exact_accuracy',accuracy,n,correct,q,v.get('truncated'),v.get('errors'),status)
   if 'mean_verifier_reward' in v:emit(base,name,'mean_reward',v['mean_verifier_reward'],n,questions=q,truncated=v.get('truncated'),errors=v.get('errors'),status=status)
 elif 'strict_accuracy' in d:
  for prefix in ['strict','loose']:emit(base,d['suite'],prefix+'_accuracy',d[prefix+'_accuracy'],d['problems'],d[prefix+'_correct'],truncated=d.get('truncated'))
 elif 'accuracy' in d and 'suite' in d:emit(base,d['suite'],'exact_accuracy',d['accuracy'],d['problems'],d.get('correct'),truncated=d.get('truncated'))
 else:source_index[str(p)]['recognized']=False

for cohort,dataset,model,root,dirs,kind in REG:
 for folder in dirs:
  for p in (Path(root)/folder).rglob('summary.json'):parse_file(p,cohort,dataset,model,Path(root))

# Early aggregate reports have model maps rather than one checkpoint per file.
for cohort,dataset,p in [
 ('Early_DAPO_Qwen25_Instruct','DAPO pilot',Path('runs/dapo_eval/summary.json')),
 ('Early_Controlled_Qwen25_Instruct','DAPO pilot, 100 updates',Path('runs/ppo_controlled_math500/summary.json')),
 ('Early_DeepScaleR_Qwen25_Instruct','DeepScaleR warm restart',Path('runs/deepscaler/math500/summary.json'))]:
 d=load(p);source_index[str(p)]={'source':str(p),'cohort':cohort,'kind':'legacy_evaluation','recognized':True}
 for method,v in d['models'].items():
  b=base_record(p,d,cohort,dataset,'Qwen/Qwen2.5-Math-1.5B-Instruct',p.parent,method)
  if cohort=='Early_DAPO_Qwen25_Instruct':benchmark='dapo_heldout'
  else:benchmark='math500'
  emit(b,benchmark,'exact_accuracy',v['accuracy'],d.get('total',d.get('problems')),v['correct'],truncated=v.get('truncated'))

# Preserve explicitly stopped DeepScaleR evaluations as partial, never as full benchmark scores.
p=Path('runs/partial_eval_snapshot/summary.json');d=load(p)
for method,scores in d.items():
 if not method.startswith('deepscaler_'):continue
 for name,v in scores.items():
  m=method.removeprefix('deepscaler_');b=base_record(p,{},'Stopped_DeepScaleR_Qwen3_4B','DeepScaleR','Qwen/Qwen3-4B',Path('runs/deepscaler_4b'),m)
  b['protocol']='greedy';b['response_cap']=16384;b['notes']='Stopped snapshot; subsets differ across methods. Not a completed matched comparison.'
  total={'math500':500,'aime2024':30,'aime2025':30}[name];status='complete' if v['scored']==total else 'partial'
  emit(b,name,'exact_accuracy',v['exact_rate'],v['scored'],v['exact_successes'],total,errors=v.get('errors'),status=status)
source_index[str(p)]={'source':str(p),'cohort':'Stopped_DeepScaleR_Qwen3_4B','kind':'partial_snapshot','recognized':True}

# All summary files are inventoried, including technical pilots and rejected archives.
for p in Path('runs').rglob('summary.json'):
 if str(p) not in source_index:
  source_index[str(p)]={'source':str(p),'cohort':p.parts[1],'kind':'auxiliary_or_technical_report','recognized':False}

def key(r):return tuple(r[k] for k in ['cohort','model','method','training_seed','protocol','response_cap','benchmark','metric'])
latest={}
for r in rows:
 if r['status'] not in ['complete','complete_subset']:continue
 k=key(r)
 if k not in latest or r['checkpoint_step']>latest[k]['checkpoint_step']:latest[k]=r
finals=list(latest.values())
for r in rows:
 if r['training_tokens']==0:r['milestone']='base'
 elif isinstance(r['training_tokens'],(int,float)):
  t=r['training_tokens'];r['milestone']='40M' if t>=40000000 else '10M' if t>=10000000 else '5M' if t>=5000000 else '1M' if t>=1000000 else 'below_1M'
 else:r['milestone']='not_recorded'
 r['is_latest_completed'] = latest.get(key(r)) is r
rows.sort(key=lambda r:tuple(str(r[k]) for k in ['cohort','protocol','method','checkpoint_step','benchmark','metric']))
fields=list(rows[0])
def save_csv(path,items,keys=fields):
 with path.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator='\n');writer.writeheader();writer.writerows(items)
save_csv(OUT/'all_evaluations.csv',rows)
save_csv(OUT/'latest_completed_evaluations.csv',finals)
(OUT/'all_evaluations.json').write_text(json.dumps(rows,indent=2))
save_csv(OUT/'source_inventory.csv',list(source_index.values()),['source','cohort','kind','recognized'])

# Preserve offline studies and audits separately from policy benchmark accuracy.
diagnostics={}
for filename in [
 'runs/experiment1/results/metrics.json','runs/experiment1/verifier_audit/summary.json','runs/experiment1/diagnostics/diagnostic.json',
 'runs/experiment2/difficulty/summary.json','runs/guru_4b/layer_analysis/main/report.json','runs/cross_model_diagnostic/report.json',
 'runs/qwen3_1p7b/diagnostic/mean_10m/summary.json','runs/dapo_qwen3_4b_base/bounded_training_audit.json']:
 p=Path(filename)
 if p.exists():diagnostics[filename]=load(p)
for p in Path('runs/critic_validation').rglob('*summary*.json'):
 diagnostics[str(p)]=load(p)
(OUT/'offline_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))

# Training measurements: do not call summed segment times full end-to-end GPU hours.
training=[]
roots=sorted({item[3] for item in REG if item[3]!='runs/guru_external_eval'})
for root in roots:
 for p in Path(root).rglob('resume_meta.json'):
  if any(x in str(p).lower() for x in ['smoke','pilot','invalid','oom','lr_pilot','preflight','compatibility']):continue
  directory=p.parent;metrics=directory/'metrics.jsonl'
  if not metrics.exists():continue
  try:a=[json.loads(x) for x in metrics.read_text().splitlines() if x.strip()];meta=load(p)
  except (ValueError,KeyError):continue
  if not a:continue
  total=previous=0
  for x in a:
   current=x.get('segment_elapsed_seconds',0)
   if current<previous:total+=previous
   previous=current
  total+=previous
  training.append({'run_directory':str(directory),'last_step':a[-1].get('step'),'generated_tokens':a[-1].get('generated_tokens'),'max_recorded_trainer_allocated_gib':max(x.get('peak_gpu_bytes',0) for x in a)/2**30,'max_recorded_trainer_reserved_gib':max(x.get('peak_gpu_reserved_bytes',0) for x in a)/2**30,'sum_logged_segment_hours':total/3600,'recent20_training_reward':sum(x.get('reward',0) for x in a[-20:])/len(a[-20:]),'note':'Trainer memory excludes independent vLLM-process allocations. Segment time excludes setup/evaluation/queue and is not full end-to-end GPU hours. Historical backup metric segments may not be present.'})
if training:save_csv(OUT/'training_measurements.csv',training,list(training[0]))

notes=[
 ['Snapshot',datetime.datetime.now().astimezone().isoformat()],
 ['Scope','Completed saved research evaluation artifacts, every recorded milestone; source paths are included. Partial/stopped results are labeled. Technical pilots are inventoried separately.'],
 ['Latest rule','Latest completed checkpoint per cohort/method/seed/protocol/benchmark/metric, not best-scoring checkpoint. Latest does not necessarily mean 10M; see milestone and training_tokens.'],
 ['GURU','193 held-out problems excluding science. Exact accuracy and mean verifier reward are distinct; some logic rewards are fractional. Per-domain outcomes are included.'],
 ['Decoding','Never compare greedy and sampled columns as identical settings. Qwen3-4B sampled external evaluations use 8K, greedy 16K; OLMo and Qwen3-1.7B use 32K.'],
 ['Sampling counts','Sampled Qwen3-4B external AIME2025 uses avg@32; most other external cells use one response per question. See samples_per_question.'],
 ['Stopped Phi','Phi separate critic stopped around 5M; most other completed Phi methods reached 10M. Missing cells are not zero.'],
 ['External metrics','Zebra exact accuracy requires a complete solution; partial-credit reward is a separate metric. IFEval strict all-instruction success differs from loose accuracy.'],
 ['POISE','Our matched PCA/ridge adaptation is not an assertion of exact official POISE implementation fidelity.'],
 ['Architecture','Head counts differ across historical experiments. New base-model final-layer ensembles use 36 heads; earlier ensemble controls may use three.'],
 ['Earlier frozen study','Original GSM8K labels/verifier were subsequently found problematic; archived MSE scores do not certify mathematical value prediction.'],
 ['No pooling','Different model families, source datasets, caps, seeds and evaluation protocols are not pooled into a universal average.'],
 ['Resources','Training measurements are logged trainer metrics, not guaranteed complete end-to-end GPU accounting.'],
 ['Evidence','Single-run numerical differences do not establish statistical significance.'],
]
wb=Workbook();wb.remove(wb.active)
def sheet(name,items,keys=None):
 ws=wb.create_sheet(name[:31])
 if not items:return ws
 if keys is None:keys=list(items[0])
 ws.append(keys)
 for item in items:
  values=[]
  for k in keys:
   value=item.get(k,'')
   if isinstance(value,(dict,list,tuple)):value=json.dumps(value,ensure_ascii=False)
   if isinstance(value,str) and len(value)>32000:value=value[:31970]+' [truncated; see source JSON]'
   values.append(value)
  ws.append(values)
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for i,k in enumerate(keys,1):
  if k in ['percent','value','sum_logged_segment_hours','max_recorded_trainer_allocated_gib','max_recorded_trainer_reserved_gib']:
   for cells in ws.iter_rows(min_row=2,min_col=i,max_col=i):cells[0].number_format='0.00'
  elif k in ['training_tokens','checkpoint_step','generated_tokens','evaluated_samples','questions','correct']:
   for cells in ws.iter_rows(min_row=2,min_col=i,max_col=i):cells[0].number_format='#,##0'
 for c in ws[1]:c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='17365D')
 for i,k in enumerate(keys,1):ws.column_dimensions[get_column_letter(i)].width=58 if k in ['source','notes','run_directory'] else 35 if k in ['model','training_dataset','cohort'] else 20
 return ws
sheet('Read_me',[{'topic':k,'detail':v} for k,v in notes])
sheet('Latest_completed',finals);sheet('All_milestones',rows)
for cohort in sorted({r['cohort'] for r in rows}):
 name=cohort.replace('Qwen3_','Q3_').replace('Qwen25_','Q25_')
 sheet(name,[r for r in rows if r['cohort']==cohort])
sheet('Training_measurements',training)
sheet('Source_inventory',list(source_index.values()))
sheet('Offline_studies',[{'source':p,'report_json':v} for p,v in diagnostics.items()])
wb.save(OUT/'all_results.xlsx')
manifest={'snapshot':notes[0][1],'evaluation_rows':len(rows),'latest_completed_rows':len(finals),'research_cohorts':len({r['cohort'] for r in rows}),'source_summary_files':len(source_index),'normalized_source_summaries':sum(x['recognized'] for x in source_index.values()),'notes':dict(notes),'artifacts':['all_results.xlsx','all_evaluations.csv','latest_completed_evaluations.csv','all_evaluations.json','offline_diagnostics.json','training_measurements.csv','source_inventory.csv']}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
