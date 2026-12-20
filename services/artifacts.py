"""可移植的数据集/模型包；只导出选定对象，不携带 Python 环境和历史缓存。"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import zipfile

import torch

import config
from services import storage
from src.modeling import build_model, IMAGENET_MEAN, IMAGENET_STD
from src.task_control import check_cancelled, track_output, begin_commit


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def temporary_zip():
    folder=config.ROOT/'tmp'/'downloads'
    folder.mkdir(parents=True,exist_ok=True)
    handle=tempfile.NamedTemporaryFile(prefix='export-',suffix='.zip',dir=folder,delete=False)
    path=Path(handle.name)
    handle.close()
    return path


def dataset_export(dataset_id):
    dataset=next((d for d in storage.catalog()['datasets'] if d['id']==dataset_id),None)
    if not dataset:
        raise ValueError('数据版本不存在')
    raw=Path(dataset['raw_dir'])
    if not storage.is_ready(raw):
        raise ValueError('数据集文件不完整或路径不可用')
    originals={}
    if dataset.get('split_manifest') and Path(dataset['split_manifest']).is_file():
        originals={str(Path(row['path'])):row for row in json.loads(Path(dataset['split_manifest']).read_text(encoding='utf-8'))}
    path=temporary_zip()
    try:
        records=[]
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
            for image in sorted(raw.rglob('*')):
                if image.is_file() and image.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'):
                    relative=image.relative_to(raw).as_posix()
                    digest=sha256(image)
                    records.append({'relative_path':relative,'sha256':digest,
                                    'origin_sha256':originals.get(str(image),{}).get('origin_sha256',digest)})
                    archive.write(image,'data/'+relative)
            archive.writestr('DATASET_INFO.json',json.dumps({'schema':'scramble-dataset-v1','name':dataset['name'],
                'kind':dataset.get('kind','original'),'image_size':dataset.get('image_size',config.IMAGE_SIZE),
                'algorithm':dataset.get('algorithm'),'transform':{k:v for k,v in (dataset.get('transform') or {}).items() if k!='directory'},
                'counts':dataset['counts'],'classes':['cat','dog']},ensure_ascii=False,indent=2))
            archive.writestr('split_manifest.json',json.dumps(records,ensure_ascii=False,indent=2))
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise


def is_dataset_package(path):
    if Path(path).suffix.lower()!='.zip':
        return False
    with zipfile.ZipFile(path) as archive:
        return 'DATASET_INFO.json' in archive.namelist()


def read_json(archive,name,limit=4*1024*1024):
    if archive.getinfo(name).file_size>limit:
        raise ValueError('包内配置文件过大')
    with archive.open(name) as stream:
        data=stream.read(limit+1)
    if len(data)>limit:
        raise ValueError('包内配置文件过大')
    return json.loads(data.decode('utf-8-sig'))


def import_dataset_package(path,root,identity,job=None):
    from PIL import Image
    from src.scrambling.registry import validate
    raw=root/'raw'
    records=[]
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist()
        if len(infos)>200000 or sum(info.file_size for info in infos)>30*1024**3:
            raise ValueError('数据包过大')
        metadata=read_json(archive,'DATASET_INFO.json')
        if metadata.get('schema')!='scramble-dataset-v1' or metadata.get('classes')!=['cat','dog']:
            raise ValueError('数据包格式或类别不支持')
        if metadata.get('kind') not in ('original','scrambled') or not isinstance(metadata.get('image_size'),int) or not 2<=metadata['image_size']<=2048:
            raise ValueError('数据版本类型或图片尺寸不支持')
        transform=metadata.get('transform') or {}
        if metadata.get('kind')=='scrambled':
            if transform.get('algorithm')!=metadata.get('algorithm'):
                raise ValueError('数据包算法记录不一致')
            transform['parameters']=validate(metadata.get('algorithm'),transform.get('parameters'))
        elif transform:
            raise ValueError('原图数据包不应包含置乱配置')
        manifest=read_json(archive,'split_manifest.json',64*1024**2)
        declared={row['relative_path']:row for row in manifest}
        if len(declared)!=len(manifest):
            raise ValueError('数据包中存在重复图片记录')
        image_infos=[info for info in infos if not info.is_dir() and info.filename.startswith('data/')]
        if len({info.filename for info in infos})!=len(infos):
            raise ValueError('数据包中存在重复文件名')
        if {info.filename[5:] for info in image_infos}!=set(declared):
            raise ValueError('数据包的文件和划分清单不一致')
        for index,info in enumerate(image_infos):
            check_cancelled(job)
            rel=PurePosixPath(info.filename[5:])
            if (len(rel.parts)!=3 or rel.parts[0] not in ('train','val','test') or rel.parts[1] not in ('cat','dog')
                or rel.name in ('.','..') or '\\' in info.filename or rel.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp')):
                raise ValueError('数据包图片路径不合法')
            target=raw.joinpath(*rel.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(info) as source,target.open('wb') as destination:
                shutil.copyfileobj(source,destination)
            digest=sha256(target)
            if digest!=declared[rel.as_posix()]['sha256']:
                raise ValueError('数据包图片校验失败')
            with Image.open(target) as image:
                if image.size!=(metadata['image_size'],metadata['image_size']):
                    raise ValueError('数据包图片尺寸与配置不一致')
                image.verify()
            records.append({'path':str(target),'source':str(target),'split':rel.parts[0],'class':rel.parts[1],
                            'sha256':digest,'origin_sha256':declared[rel.as_posix()].get('origin_sha256',digest)})
            if job:
                job.set_progress(95*(index+1)/max(1,len(image_infos)),f'导入已划分数据 {index+1}/{len(image_infos)} 张')
    counts=storage.counts(raw)
    if counts!=metadata['counts'] or not storage.is_ready(raw):
        raise ValueError('数据包数量不完整')
    storage.write_json(root/'split_manifest.json',records)
    return {'id':identity,'name':metadata['name'],'created_at':time.time(),'status':'ready','kind':metadata.get('kind','original'),
            'algorithm':metadata.get('algorithm'),'transform':transform or None,'image_size':metadata['image_size'],
            'raw_dir':str(raw),'counts':counts,'split_manifest':str(root/'split_manifest.json'),'imported_package':True,
            'source_lineage_verified':False,'scrambled_dir':None,'scramble_id':None,'active_experiment':None}


def model_export(model_id):
    from services.saved_evaluation import model_catalog
    model=next((m for m in model_catalog() if m['id']==model_id),None)
    if not model:
        raise ValueError('模型不存在')
    path=temporary_zip()
    settings={key:value for key,value in model.items() if not key.startswith('_')}
    settings.update(bundle_schema='classifier-bundle-v1',classes=model['_classes'],preprocess=model['_preprocess'])
    config_path=model['_path'].parent/'config.json'
    if config_path.is_file():
        settings.update(json.loads(config_path.read_text(encoding='utf-8')))
    settings['weights_sha256']=sha256(model['_path'])
    try:
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED) as archive:
            archive.write(model['_path'],'model.pth')
            archive.writestr('config.json',json.dumps(settings,ensure_ascii=False,indent=2))
            for name in ('metrics.json','training_config.json','README.md'):
                source=model['_path'].parent/name
                if source.is_file():
                    archive.write(source,name)
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise


def import_model(job,path):
    identity=storage.new_id('imported-model')
    folder=config.MODEL_DIR/'imported_classifier'/identity
    track_output(job,folder)
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        allowed={'model.pth','config.json','metrics.json','training_config.json','README.md'}
        if set(names)-allowed or len(names)!=len(set(names)) or not {'model.pth','config.json'}<=set(names):
            raise ValueError('请选择本系统导出的模型 ZIP（包含 model.pth 和 config.json）')
        if sum(i.file_size for i in archive.infolist())>600*1024**2:
            raise ValueError('模型包解压后不能超过 600MB')
        settings=read_json(archive,'config.json')
        arch=settings.get('arch')
        size=settings.get('image_size')
        prep=settings.get('preprocess',{})
        if arch not in ('resnet18','resnet50','vit_b_16') or settings.get('classes')!=['cat','dog'] or not isinstance(size,int) or not 16<=size<=512:
            raise ValueError('模型结构、类别或输入尺寸不支持')
        if prep.get('resize')!=[size,size] or len(prep.get('mean',[]))!=3 or len(prep.get('std',[]))!=3:
            raise ValueError('模型预处理参数不完整')
        import math
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in prep['mean']+prep['std']) or min(prep['std'])<=0:
            raise ValueError('模型标准化参数不合法')
        if settings.get('trained_transform'):
            from src.scrambling.registry import validate
            transform=settings['trained_transform']
            transform['parameters']=validate(transform.get('algorithm'),transform.get('parameters'))
            transform.pop('directory',None)
        folder.mkdir(parents=True)
        try:
            with archive.open('model.pth') as source,(folder/'model.pth').open('wb') as destination:
                shutil.copyfileobj(source,destination)
            check_cancelled(job)
            if settings.get('weights_sha256') and sha256(folder/'model.pth')!=settings['weights_sha256']:
                raise ValueError('模型权重校验失败')
            model=build_model(2,arch,image_size=size)
            model.load_state_dict(torch.load(folder/'model.pth',map_location='cpu',weights_only=True),strict=True)
            del model
            for name in ('metrics.json','training_config.json'):
                if name in names:
                    storage.write_json(folder/name,read_json(archive,name))
            if not (folder/'metrics.json').exists():
                storage.write_json(folder/'metrics.json',{})
            settings['source_experiment_id']=settings.get('experiment_id')
            settings['experiment_id']=identity
            settings['name']='导入模型 / '+str(settings.get('name',arch))[:100]
            settings['source_lineage_verified']=False
            begin_commit(job)
            storage.write_json(folder/'config.json',settings)
        except Exception:
            if folder.resolve().is_relative_to((config.MODEL_DIR/'imported_classifier').resolve()):
                shutil.rmtree(folder)
            raise
    job.set_progress(100,'模型已导入，可在识别评估中选择；来源训练样本需另行确认')
    return {'model_id':f'bundle:imported_classifier:{identity}'}
