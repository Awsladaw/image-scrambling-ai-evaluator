"""独立训练：只读取用户选定的数据版本，不调用任何置乱算法。"""
import hashlib
import json
from pathlib import Path
import shutil
import time

import config
from services import storage
from src import train
from src.modeling import IMAGENET_MEAN, IMAGENET_STD
from src.runtime import configure_device, device_metadata
from src.task_control import JobCancelled, check_cancelled, track_output, begin_commit


def selections(dataset_ids, image_size, include_original=False):
    catalog={d['id']:d for d in storage.catalog()['datasets']}
    chosen=[]
    for identity in dataset_ids:
        dataset=catalog.get(identity)
        if not dataset or dataset.get('status')!='ready' or not storage.is_ready(dataset['raw_dir']):
            raise ValueError('训练数据版本不存在或不完整')
        if dataset.get('kind')=='scrambled' and dataset.get('image_size')!=image_size:
            raise ValueError('已置乱图片必须保持生成时尺寸，不能在训练时重新缩放')
        if 'val' not in dataset['counts'] or not all(dataset['counts']['val'].values()):
            raise ValueError(f'{dataset["name"]} 没有独立验证集；请导入时预留验证集后再训练')
        if include_original and dataset.get('source_dataset'):
            original=catalog.get(dataset['source_dataset'])
            if original and original['id'] not in [d['id'] for d in chosen]:
                if 'val' not in original['counts']:
                    raise ValueError('对应原图缺少独立验证集')
                chosen.append(original)
        if identity not in [d['id'] for d in chosen]:
            chosen.append(dataset)
    if not chosen:
        raise ValueError('至少选择一个训练数据版本')
    return chosen


def run(job,dataset_ids,arch='resnet18',epochs=10,batch_size=16,lr=.001,optimizer='adamw',image_size=224,
        device=None,pretrained=False,weight_decay=.01,early_stopping=3,seed=42,include_original=False,initial_model_id=None):
    selected=selections(dataset_ids,image_size,include_original)
    device=configure_device(device)
    initialization=resolve_initial(initial_model_id,arch,image_size,pretrained)
    preprocess=initialization['_preprocess'] if initialization else {'resize':[image_size,image_size],'mean':IMAGENET_MEAN,'std':IMAGENET_STD}
    records=[]
    summary=[]
    try:
        for index,dataset in enumerate(selected):
            check_cancelled(job)
            audit_splits(job,dataset)
            initialization_audit=None
            if initialization:
                from services.saved_evaluation import _audit_test
                from torchvision.datasets import ImageFolder
                _,initialization_audit=_audit_test(job,initialization,dataset,ImageFolder(str(Path(dataset['raw_dir'])/'test')))
            identity=storage.new_id('experiment')
            root=storage.experiment_root()/identity
            track_output(job,root)
            output=root/'conditions'/'dataset'
            parameters={'training_mode':'prepared_dataset_training','arch':arch,'epochs':epochs,'batch_size':batch_size,
                        'lr':lr,'optimizer':optimizer,'image_size':image_size,'pretrained':pretrained,'weight_decay':weight_decay,
                        'early_stopping':early_stopping,'seed':seed,'selection_split':'val','augmentation':'none',
                        'source_dataset_id':dataset['id'],'trained_transform':dataset.get('transform'),
                        'input_kind':dataset.get('kind','original'),'scrambling_during_training':False,**device_metadata(device)}
            if initialization:
                parameters.update(source_model_experiment=initialization['experiment_id'],
                                  source_model_sha256=hashlib.sha256(initialization['_path'].read_bytes()).hexdigest(),
                                  initialization_data_audit=initialization_audit)
            manifest=dataset.get('split_manifest')
            if manifest and Path(manifest).is_file():
                parameters['source_split_manifest_sha256']=hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
            record={'id':identity,'dataset_id':dataset['id'],'dataset_name':dataset['name'],'counts':dataset['counts'],
                    'created_at':time.time(),'status':'running','parameters':parameters,'algorithm':dataset.get('algorithm','original'),
                    'results_dir':str(root/'conditions'),'variants':['dataset']}
            records.append(record)
            storage.save_experiment(record)
            if manifest and Path(manifest).is_file():
                shutil.copy2(manifest,root/'split_manifest.json')
            def progress(percent,message):
                job.set_progress((index+percent/100)/len(selected)*96,f'{index+1}/{len(selected)} · {dataset["name"]} · {message}')
            result=train.run(dataset['raw_dir'],output,arch=arch,epochs=epochs,batch_size=batch_size,lr=lr,optimizer=optimizer,
                             image_size=image_size,device=str(device),pretrained=pretrained,weight_decay=weight_decay,
                             early_stopping=early_stopping,seed=seed,progress_callback=progress,cancel_callback=lambda:check_cancelled(job),
                             initial_weights=initialization['_path'] if initialization else None,preprocess=preprocess)
            parameters['training_precision']=result.get('training_precision')
            parameters['evaluation_precision']='float32'
            result['parameters']=parameters
            storage.write_json(output/'metrics.json',result)
            bundle=config.MODEL_DIR/'trained_classifier'/identity
            track_output(job,bundle)
            bundle.mkdir(parents=True)
            shutil.copy2(output/'best.pth',bundle/'model.pth')
            settings={**parameters,'classes':result['classes'],'experiment_id':identity,
                      'name':f'{arch} / {dataset["name"]}', 'bundle_schema':'classifier-bundle-v1',
                      'preprocess':preprocess}
            storage.write_json(bundle/'config.json',settings)
            storage.write_json(bundle/'metrics.json',result)
            storage.write_json(bundle/'training_config.json',parameters)
            (bundle/'README.md').write_text('该模型只读取保存的数据集训练，不在训练中重复置乱。\n输入和类别映射见 config.json，训练记录见 training_config.json。\n',encoding='utf-8')
            record.update(model_bundle=str(bundle),test_accuracy=result['best_test_acc'],best_epoch=result.get('best_epoch'))
            summary.append({'experiment_id':identity,'dataset_id':dataset['id'],'model_bundle':str(bundle),'test_acc':result['best_test_acc']})
        begin_commit(job)
        for record in records:
            record.update(status='done',finished_at=time.time())
            storage.save_experiment(record)
            storage.update_dataset(record['dataset_id'],active_experiment=record['id'])
        job.set_progress(100,f'已完成 {len(summary)} 个数据版本的独立训练，模型已保存')
        return {'experiment_id':records[-1]['id'],'summary':summary,'model_count':len(summary)}
    except Exception as exc:
        for record in records:
            record.update(status='cancelled' if isinstance(exc,JobCancelled) else 'error',error=str(exc),finished_at=time.time())
            storage.save_experiment(record)
        raise


def resolve_initial(model_id,arch,image_size,pretrained=False):
    if not model_id:
        return None
    if pretrained:
        raise ValueError('已有模型初始化与 ImageNet 初始化只能选择一种')
    from services.saved_evaluation import model_catalog
    model=next((m for m in model_catalog() if m['id']==model_id),None)
    if not model or model['arch']!=arch or model['image_size']!=image_size:
        raise ValueError('初始化模型须与所选结构和输入尺寸一致')
    return model


def audit_splits(job,dataset):
    """在训练前核对保存的文件，并拒绝跨训练、验证、测试划分的精确重复。"""
    manifest=dataset.get('split_manifest')
    entries=json.loads(Path(manifest).read_text(encoding='utf-8')) if manifest and Path(manifest).is_file() else []
    expected={str(Path(row['path'])):row for row in entries}
    seen={}
    root=Path(dataset['raw_dir'])
    for split in ('train','val','test'):
        for path in sorted((root/split).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):
                continue
            check_cancelled(job)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            row=expected.get(str(path),{})
            if entries and (not row or row.get('sha256')!=digest or row.get('split')!=split):
                raise ValueError('训练数据与保存的文件清单不一致，请重新导入或生成数据版本')
            for identity in {digest,row.get('origin_sha256')} - {None}:
                if identity in seen and seen[identity]!=split:
                    raise ValueError('训练、验证和测试集存在精确重合图片，请重新划分独立数据集')
                seen[identity]=split
