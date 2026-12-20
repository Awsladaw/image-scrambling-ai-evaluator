"""A persistent local batch, executed as one mutually exclusive web background job."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import config
from services import storage, pipeline, training, saved_evaluation, dataset_preparation
from services.job_manager import Job
from src import train
from src.modeling import IMAGENET_MEAN, IMAGENET_STD
from src.scrambling import registry
from src.task_control import JobCancelled


class Stage(Job):
    def __init__(self, outer, index, total, label):
        super().__init__('evaluate',{})
        self.outer,self.index,self.total,self.label=outer,index,total,label

    def check_cancelled(self):
        self.outer.check_cancelled()

    def begin_commit(self):
        self.check_cancelled()

    def set_progress(self, percent, message=''):
        self.check_cancelled()
        self.outer.set_progress((self.index+percent/100)/self.total*99,
                                f'{self.label} · {message}')


def conditions():
    return [('original',None,None)]+[(a,a,registry.validate(a)) for a in registry.SCHEMAS]


def _pilots(source, versions, root, job, seed):
    """Choose the SAME original identities in every condition; never create a test folder."""
    entries=json.loads(Path(source['split_manifest']).read_text(encoding='utf-8'))
    rng=np.random.default_rng(seed)
    selected={}
    for split,n in [('train',1000),('val',250)]:
        for label in ('cat','dog'):
            rows=sorted([r for r in entries if r['split']==split and r['class']==label],key=lambda r:r['origin_sha256'])
            indices=sorted(rng.choice(len(rows),size=min(n,len(rows)),replace=False).tolist())
            selected[split,label]={rows[i]['origin_sha256'] for i in indices}
    manifests={}
    for key,dataset in versions.items():
        destination=root/key
        rows=json.loads(Path(dataset['split_manifest']).read_text(encoding='utf-8'))
        chosen=[]
        for row in rows:
            job.check_cancelled()
            if row['split']=='test' or row['origin_sha256'] not in selected.get((row['split'],row['class']),set()):
                continue
            target=destination/row['split']/row['class']/Path(row['path']).name
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                shutil.copy2(row['path'],target)
            if hashlib.sha256(target.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('候选子集文件与数据版本不一致')
            chosen.append({**row,'path':str(target)})
        expected=sum(map(len,selected.values()))
        if len(chosen)!=expected:
            raise ValueError('候选子集没有保持同一批原始身份')
        manifests[key]=chosen
    storage.write_json(root/'subset_manifest.json',manifests)
    return {key:root/key for key in versions}


def _publish(root, dataset, result, params, identity, name):
    output=root/'conditions'/'dataset'
    bundle=config.MODEL_DIR/'trained_classifier'/identity
    bundle.mkdir(parents=True,exist_ok=True)
    shutil.copy2(output/'best.pth',bundle/'model.pth')
    preprocess={'resize':[params['image_size']]*2,'mean':IMAGENET_MEAN,'std':IMAGENET_STD}
    settings={**params,'classes':result['classes'],'experiment_id':identity,'name':name,
              'bundle_schema':'classifier-bundle-v1','preprocess':preprocess}
    for filename,value in [('config.json',settings),('training_config.json',params),('metrics.json',result)]:
        storage.write_json(bundle/filename,value)
    (bundle/'README.md').write_text('本机批量训练模型；类别、原图/置乱条件、输入预处理及训练参数见config.json。',encoding='utf-8')
    shutil.copy2(dataset['split_manifest'],root/'split_manifest.json')
    record={'id':identity,'dataset_id':dataset['id'],'dataset_name':dataset['name'],'counts':dataset['counts'],
            'created_at':time.time(),'status':'done','parameters':params,'algorithm':dataset.get('algorithm','original'),
            'results_dir':str(root/'conditions'),'variants':['dataset'],'model_bundle':str(bundle),
            'test_accuracy':result['best_test_acc'],'best_epoch':result['best_epoch']}
    storage.save_experiment(record)
    storage.update_dataset(dataset['id'],active_experiment=identity)
    return {'experiment_id':identity,'model_id':f'bundle:trained_classifier:{identity}',
            'model_bundle':str(bundle),'dataset_id':dataset['id'],'metrics':result}


def _summary(root,state):
    rows=[]
    for run_id,formal in state['formal'].items():
        rows.append({'run':run_id,'train_condition':formal['condition'],'test_condition':formal['condition'],
                     'seed':formal['seed'],'accuracy':formal['metrics']['best_test_acc'],
                     'macro_f1':formal['metrics']['test_report'].get('macro_f1')})
    rows.extend(state['cross_evaluation'].values())
    storage.write_json(root/'summary.json',{'status':state['status'],'selected_lr':state.get('selected_lr'),
                       'counts':state.get('counts'),'rows':rows,'completed_formal_models':len(state['formal']),
                       'source_data_retained':True,'scope':state['spec']})
    temporary=root/'summary.csv.tmp'
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['run','train_condition','test_condition','seed','accuracy','macro_f1'])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(root/'summary.csv')
    return rows


def run(job,source_dataset_id,epochs=15,batch_size=16,seeds=None,resume_batch_id=None):
    seeds=seeds or [42]
    identity=resume_batch_id or storage.new_id('batch')
    if Path(identity).name!=identity or not identity.startswith('batch-'):
        raise ValueError('无效批次编号')
    root=config.RESULTS_DIR/'batches'/identity
    root.mkdir(parents=True,exist_ok=True)
    spec={'source_dataset_id':source_dataset_id,'epochs':epochs,'batch_size':batch_size,'seeds':seeds,
          'arch':'resnet18','learning_rates':[.0001,.0003,.001],'pilot_epochs':3,'weight_decay':.01,
          'early_stopping':5,'image_size':224,'device':'cuda','shutdown_computer':False}
    state_path=root/'state.json'
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['spec']!=spec:
            raise ValueError('恢复参数与原批次不同，拒绝覆盖')
    else:
        state={'id':identity,'spec':spec,'created_at':time.time(),'status':'running','datasets':{},'pilots':{},'formal':{},'cross_evaluation':{}}
    state.update(status='running',job_id=job.id,error=None)
    total=1+4+15+len(seeds)*5+len(seeds)*20
    index=0

    def save():
        state['updated_at']=time.time()
        storage.write_json(state_path,state)
        _summary(root,state)

    def stage(label):
        nonlocal index
        control=Stage(job,index,total,label)
        index+=1
        control.set_progress(0,label)
        state['current_stage']=label
        save()
        return control

    try:
        from src.runtime import configure_device,device_metadata
        device=configure_device('cuda')
        state['runtime']=device_metadata(device)
        # Prevent automatic sleep while this local process is actually working.
        if __import__('os').name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        source=next(d for d in storage.catalog()['datasets'] if d['id']==state['datasets'].get('original',source_dataset_id))
        control=stage('原始数据去重与独立划分')
        if 'original' not in state['datasets']:
            try:
                source=dataset_preparation.prepare(source,control)
            except JobCancelled:
                control.cleanup_outputs()
                raise
            state['datasets']['original']=source['id']
            state['counts']=source['counts']
            save()
        training.audit_splits(control,source)
        if source.get('image_size')!=224:
            raise ValueError('本批次要求224×224图片')
        versions={'original':source}
        for key,algorithm,p in conditions()[1:]:
            control=stage(f'生成 {key} 数据集')
            if key not in state['datasets']:
                if shutil.disk_usage(config.DATA_ROOT).free<20*1024**3:
                    raise RuntimeError('数据盘不足20GiB，暂停生成新数据')
                try:
                    result=pipeline.run_scramble(algorithm=algorithm,source_dataset_id=source['id'],parameters=p,job=control)
                except JobCancelled:
                    control.cleanup_outputs()
                    raise
                state['datasets'][key]=result['datasets'][0]['id']
                save()
            versions[key]=next(d for d in storage.catalog()['datasets'] if d['id']==state['datasets'][key])
            training.audit_splits(control,versions[key])
        job.check_cancelled()
        subsets=_pilots(source,versions,root/'pilot_data',job,20261118)
        for lr in spec['learning_rates']:
            for key in versions:
                trial=f'{key}_{lr:g}'
                control=stage(f'验证集调参 {trial}')
                if trial not in state['pilots']:
                    output=root/'pilots'/trial
                    result=train.run(subsets[key],output,arch='resnet18',epochs=3,batch_size=batch_size,lr=lr,
                        optimizer='adamw',device='cuda',image_size=224,seed=42,pretrained=True,weight_decay=.01,
                        early_stopping=0,validation_only=True,checkpoint=True,resume=True,
                        progress_callback=control.set_progress,cancel_callback=control.check_cancelled)
                    state['pilots'][trial]=result
                    save()
                    for filename in ['best.pth','last_checkpoint.pth']:
                        (output/filename).unlink(missing_ok=True)
        selected=min(spec['learning_rates'],key=lambda lr:(-sum(state['pilots'][f'{k}_{lr:g}']['best_validation_acc'] for k in versions)/5,lr))
        if state.get('selected_lr',selected)!=selected:
            raise ValueError('候选参数选择发生变化，拒绝覆盖已完成实验')
        state['selected_lr']=selected
        save()
        for seed in seeds:
            for key,dataset in versions.items():
                run_id=f'{key}_seed{seed}'
                control=stage(f'正式训练 {run_id}')
                if run_id in state['formal']:
                    continue
                experiment_id=f'{identity}-{run_id}'
                experiment_root=storage.experiment_root()/experiment_id
                output=experiment_root/'conditions'/'dataset'
                if (output/'metrics.json').is_file():
                    result=json.loads((output/'metrics.json').read_text(encoding='utf-8'))
                else:
                    result=train.run(dataset['raw_dir'],output,arch='resnet18',epochs=epochs,batch_size=batch_size,
                        lr=selected,optimizer='adamw',device='cuda',image_size=224,seed=seed,pretrained=True,weight_decay=.01,
                        early_stopping=5,checkpoint=True,resume=True,
                        progress_callback=control.set_progress,cancel_callback=control.check_cancelled)
                params={**spec,'seed':seed,'lr':selected,'pretrained':True,'selection_split':'val','augmentation':'none',
                        'training_mode':'prepared_dataset_training','input_kind':dataset['kind'],
                        'source_dataset_id':dataset['id'],'trained_transform':dataset.get('transform'),
                        'scrambling_during_training':False,'batch_id':identity,**state['runtime']}
                result['parameters']=params
                storage.write_json(output/'metrics.json',result)
                published=_publish(experiment_root,dataset,result,params,experiment_id,f'本机批次 · ResNet18 · {key} · seed{seed}')
                state['formal'][run_id]={**published,'condition':key,'seed':seed}
                save()
                (output/'last_checkpoint.pth').unlink(missing_ok=True)
        for run_id,model in state['formal'].items():
            for key,dataset in versions.items():
                if key==model['condition']:
                    continue
                cell=f'{run_id}__{key}'
                control=stage(f'交叉测试 {cell}')
                if cell in state['cross_evaluation']:
                    continue
                result=saved_evaluation.run(control,model['model_id'],dataset['id'],'dataset',[],input_source='saved',
                                           batch_size=32,device='cuda',input_mode='prepared')
                report=result['summary'][0]['test_report']
                state['cross_evaluation'][cell]={'run':run_id,'train_condition':model['condition'],'test_condition':key,
                    'seed':model['seed'],'accuracy':report['accuracy'],'macro_f1':report['macro_f1']}
                save()
        job.check_cancelled()
        state['status']='done'
        state['finished_at']=time.time()
        save()
        job.set_progress(100,'本机批次完成，模型、对照指标和日志已保存')
        return {'batch_id':identity,'batch_root':str(root),'formal_models':len(state['formal']),
                'summary':str(root/'summary.csv'),'selected_lr':selected}
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,JobCancelled) else 'error',error=f'{type(exc).__name__}: {exc}')
        save()
        raise
    finally:
        if __import__('os').name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
