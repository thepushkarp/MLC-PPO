"""Maintain configurable GPU workers and CPU graders, including PBS continuations."""
import datetime
import fcntl
import json
from pathlib import Path
import os
import subprocess
import time
from guru_passk.config import ROOT,FAMILIES
from guru_passk.queue import connection,counts


def states(jobs):
    if not jobs:return {}
    result=subprocess.run(['qstat','-x','-f','-F','json',*jobs],text=True,capture_output=True)
    try:return {job:info['job_state'] for job,info in json.loads(result.stdout)['Jobs'].items()}
    except (ValueError,KeyError):return None


def main():
    lock=(ROOT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    path=ROOT/'worker_jobs.json';jobs=json.loads(path.read_text()) if path.exists() else []
    began=time.monotonic();last_report=0
    while not (ROOT/'STOP').exists():
        pilots={family:ROOT/'pilots'/(family+'.json') for family in FAMILIES}
        if not all(p.exists() and json.loads(p.read_text()).get('passed') for p in pilots.values()):
            (ROOT/'controller_status.json').write_text(json.dumps({'status':'waiting for five drafting/verifier pilots','ready':[f for f,p in pilots.items() if p.exists()]},indent=2)+'\n')
            time.sleep(15);continue
        statuses=states([job['job'] for job in jobs])
        if statuses is None:
            print('PBS status unavailable; retrying without reclaiming active tasks',flush=True)
            time.sleep(30);continue
        active={job for job,state in statuses.items() if state in {'R','Q','H','W','T','B','E'}}
        db=connection()
        for item in db.execute('SELECT id,status,owner,attempts FROM tasks WHERE status IN ("running","scoring")').fetchall():
            if item['owner'] not in active:
                status='pending' if item['status']=='running' else 'generated'
                db.execute('UPDATE tasks SET status=?,owner=NULL,error=? WHERE id=?',
                           (status,'Recovered after worker exit; completed batches preserved',item['id']))
        # Retry failed tasks a bounded number of times. Preserve persistent failures.
        db.execute('UPDATE tasks SET status="pending",owner=NULL WHERE status="failed_generation" AND attempts<5')
        db.execute('UPDATE tasks SET status="generated",owner=NULL WHERE status="failed_scoring" AND attempts<5')
        db.close();current=counts()
        capacity_path=ROOT/'worker_capacity.json'
        capacity=json.loads(capacity_path.read_text()) if capacity_path.exists() else {}
        needed={'generate':int(capacity.get('gpu_workers',6)) if current.get('pending',0) else 0,
                'score':4 if any(current.get(s,0) for s in ['pending','running','generated','scoring']) else 0}
        for role,target in needed.items():
            running=sum(job['role']==role and job['job'] in active for job in jobs)
            for _ in range(max(0,target-running)):
                if role=='generate':command=['qsub','-v','ROLE=worker','pbs_guru_passk_gpu.sh']
                else:command=['qsub','-l','select=1:ncpus=4:mem=16gb','-v','ROLE=score','pbs_guru_passk_cpu.sh']
                job=subprocess.check_output(command,text=True).strip()
                jobs.append({'job':job,'role':role,'submitted':datetime.datetime.now().astimezone().isoformat()})
                path.write_text(json.dumps(jobs,indent=2)+'\n');print('submitted',job,role,flush=True)
        if time.monotonic()-last_report>300:
            from guru_passk.report import build_report
            print(json.dumps(build_report()),flush=True);last_report=time.monotonic()
        if not any(current.get(s,0) for s in ['pending','running','generated','scoring']):
            from guru_passk.report import build_report
            result=build_report();result['status']='finished' if not any(current.get(s,0) for s in ['failed_generation','failed_scoring']) else 'finished_with_errors'
            (ROOT/'final_status.json').write_text(json.dumps(result,indent=2)+'\n');break
        if time.monotonic()-began>70*3600:
            successor=subprocess.check_output(['qsub','-v','ROLE=controller','pbs_guru_passk_cpu.sh'],text=True).strip()
            (ROOT/'controller_continuation.json').write_text(json.dumps({'job':successor,'previous':os.environ.get('PBS_JOBID')},indent=2)+'\n')
            break
        time.sleep(30)


if __name__=='__main__':main()
