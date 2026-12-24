"""Promote the measured scheduler after its GPU pilot, restoring eight workers."""
import datetime
import json
import os
import subprocess
import time

from guru_passk.config import ROOT


def main():
    pilot=os.environ['PILOT_JOB'];family=os.environ.get('FAMILY','smollm3')
    integration_job=os.environ.get('INTEGRATION_JOB')
    backend_job=os.environ.get('BACKEND_JOB')
    trace_job=os.environ.get('TRACE_JOB')
    path=ROOT/'throughput_pilot'/(family+'.json')
    while True:
        if path.exists():
            result=json.loads(path.read_text())
            integration_path=ROOT/'throughput_pilot/integration.json'
            if integration_job and not integration_path.exists():
                process=subprocess.run(['qstat','-x','-f','-F','json',integration_job],capture_output=True,text=True)
                try:state=json.loads(process.stdout)['Jobs'][integration_job]['job_state']
                except (ValueError,KeyError):state='unknown'
                if state!='F':
                    time.sleep(15);continue
                result['passed']=False
            elif integration_job and not json.loads(integration_path.read_text()).get('passed'):
                result['passed']=False
            integration=json.loads(integration_path.read_text()) if integration_path.exists() else {}
            trace_path=ROOT/'throughput_pilot/trace_replay.json'
            if trace_job and not trace_path.exists():
                process=subprocess.run(['qstat','-x','-f','-F','json',trace_job],capture_output=True,text=True)
                try:state=json.loads(process.stdout)['Jobs'][trace_job]['job_state']
                except (ValueError,KeyError):state='unknown'
                if state!='F':
                    time.sleep(15);continue
            replay=json.loads(trace_path.read_text()) if trace_path.exists() else integration.get('trace_replay',{})
            replay_speedup=replay.get('speedup',0)
            passed=result.get('passed') and integration.get('passed') and replay_speedup>=1.
            settings={'mode':'rolling' if passed else 'legacy','request_pool':128,
                      'drafting':'model-specific validated backends.json','pilot':str(path),
                      'timestamp':datetime.datetime.now().astimezone().isoformat(),
                      'bounded_pilot_speedup':result.get('rolling_vs_static_speedup'),
                      'observed_length_replay_speedup':replay_speedup}
            (ROOT/'scheduler.json').write_text(json.dumps(settings,indent=2)+'\n')
            break
        process=subprocess.run(['qstat','-x','-f','-F','json',pilot],capture_output=True,text=True)
        try:
            state=json.loads(process.stdout)['Jobs'][pilot]['job_state']
        except (ValueError,KeyError):
            time.sleep(15);continue
        if state=='F':
            settings={'mode':'legacy','reason':'GPU pilot did not pass; previous scheduler retained'}
            (ROOT/'scheduler.json').write_text(json.dumps(settings,indent=2)+'\n')
            break
        time.sleep(15)
    if backend_job:
        while True:
            process=subprocess.run(['qstat','-x','-f','-F','json',backend_job],capture_output=True,text=True)
            try:state=json.loads(process.stdout)['Jobs'][backend_job]['job_state']
            except (ValueError,KeyError):state='unknown'
            if state=='F':break
            time.sleep(15)
        # Any process predating the backend configuration change retires after saving its work.
        from guru_passk.queue import connection,retire_workers
        db=connection()
        owners=[row[0] for row in db.execute('SELECT DISTINCT owner FROM tasks WHERE status="running"')]
        db.close();retire_workers(owners)
    (ROOT/'worker_capacity.json').write_text(json.dumps({'gpu_workers':8,'note':'Throughput pilots finished; evaluation capacity restored'},indent=2)+'\n')
    print(json.dumps(settings),flush=True)


if __name__=='__main__':main()
