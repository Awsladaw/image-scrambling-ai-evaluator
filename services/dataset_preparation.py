"""Prepare an independent, exact-deduplicated split without altering source images."""
from collections import defaultdict
import hashlib
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import config
from services import storage, training
from src.task_control import check_cancelled, track_output, begin_commit


def prepare(source, job=None, seed=42):
    if 'val' in source['counts'] and all(source['counts']['val'].values()):
        training.audit_splits(job, source)
        return source
    root_source=Path(source['raw_dir']).resolve()
    files=sorted(p for p in root_source.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'))
    groups=defaultdict(list)
    for index,path in enumerate(files):
        check_cancelled(job)
        label=path.parent.name.lower()
        if label not in ('cat','dog'):
            raise ValueError('源数据存在未识别类别')
        with Image.open(path) as image:
            if image.size!=(source.get('image_size',224),)*2:
                raise ValueError(f'源图片尺寸不一致：{path}')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        groups[digest].append({'path':str(path),'class':label,'sha256':digest,'origin_sha256':digest})
        if job and index%100==0:
            job.set_progress(index/max(1,len(files))*35,f'核对原始图片 {index}/{len(files)}')
    conflict={key for key,rows in groups.items() if len({r['class'] for r in rows})>1}
    unique=[min(rows,key=lambda r:r['path']) for key,rows in sorted(groups.items()) if key not in conflict]
    identity=storage.new_id('dataset')
    root=config.DATA_ROOT/'datasets'/identity
    track_output(job,root)
    root.mkdir(parents=True,exist_ok=False)
    raw=root/'raw'
    rng=np.random.default_rng(seed)
    entries=[]
    for label in ('cat','dog'):
        candidates=[r for r in unique if r['class']==label]
        order=rng.permutation(len(candidates))
        n_train,n_val=round(len(candidates)*.65),round(len(candidates)*.15)
        for split,indices in [('train',order[:n_train]),('val',order[n_train:n_train+n_val]),('test',order[n_train+n_val:])]:
            directory=raw/split/label
            directory.mkdir(parents=True)
            for i in indices:
                check_cancelled(job)
                row=candidates[int(i)]
                target=directory/Path(row['path']).name
                if target.exists():
                    raise ValueError('图片名称冲突，拒绝覆盖')
                shutil.copy2(row['path'],target)
                entries.append({**row,'path':str(target),'source':row['path'],'split':split})
                if job and len(entries)%100==0:
                    job.set_progress(35+len(entries)/len(unique)*55,f'独立划分 {len(entries)}/{len(unique)}')
    report={'source_dataset_id':source['id'],'valid_source_images':len(files),'unique_images':len(unique),
            'duplicate_groups':sum(len(v)>1 for v in groups.values()),'conflict_groups':len(conflict),
            'conflict_images_excluded':sum(len(groups[k]) for k in conflict),
            'same_class_redundant_images_excluded':len(files)-len(unique)-sum(len(groups[k]) for k in conflict),
            'conflicting_images':[r for k in sorted(conflict) for r in groups[k]],
            'seed':seed,'policy':'unique SHA256, stratified train65/val15/test20','near_duplicates_checked':False}
    dataset={'id':identity,'name':f'猫狗原图（本机去重清洗，{len(unique)}张）','kind':'original','status':'ready',
             'created_at':time.time(),'raw_dir':str(raw),'counts':storage.counts(raw),'image_size':source.get('image_size',224),
             'seed':seed,'split_ratio':.8,'validation_ratio':.15,'max_per_class':None,'split_manifest':str(root/'split_manifest.json'),
             'scrambled_dir':None,'scramble_id':None,'active_experiment':None,'source_import_id':source['id'],
             'preparation_report':str(root/'preparation-report.json')}
    storage.write_json(root/'split_manifest.json',entries)
    storage.write_json(root/'preparation-report.json',report)
    storage.write_json(root/'dataset.json',dataset)
    training.audit_splits(job,dataset)
    if not storage.is_ready(raw):
        raise ValueError('清洗后独立训练、验证或测试集为空')
    begin_commit(job)
    storage.publish_dataset(dataset)
    return dataset
