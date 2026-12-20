"""独立数据生成 → 保存/导入 → 训练 → 模型包 → 识别的回归验证。"""
import io
import asyncio
import json
from pathlib import Path
import shutil
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.scrambling import registry
from src.scrambling.arnold import scramble
from services import pipeline,storage,training,artifacts,saved_evaluation,inference
from services.job_manager import Job
from src import train


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.fc=nn.Linear(4,2)
    def forward(self,x):
        return self.fc(self.features(x).flatten(1))


class AlgorithmTests(unittest.TestCase):
    def test_all_algorithms_are_reproducible_bijections_and_invert_exactly(self):
        pixels=np.random.default_rng(42).integers(0,256,(32,32,3),dtype=np.uint8)
        for algorithm in registry.SCHEMAS:
            with self.subTest(algorithm=algorithm):
                p=registry.validate(algorithm)
                result=registry.transform(pixels,algorithm,p)
                index,metadata=registry.permutation(32,algorithm,p)
                self.assertEqual(len(np.unique(index)),32*32)
                self.assertFalse(np.array_equal(result,pixels))
                self.assertTrue(np.array_equal(result,registry.transform(pixels,algorithm,p)))
                self.assertTrue(np.array_equal(pixels,registry.transform(result,algorithm,p,inverse=True)))
                for c in range(3):
                    self.assertTrue(np.array_equal(np.sort(pixels[:,:,c],axis=None),np.sort(result[:,:,c],axis=None)))
                self.assertTrue(metadata['permutation_sha256'])
        self.assertTrue(np.array_equal(registry.transform(pixels,'arnold',{'iterations':2}),scramble(pixels,2)))

    def test_rules_and_parameters_are_checked_and_degeneracy_is_reported(self):
        for algorithm,p in [('logistic',{'r':5}),('lorenz',{'dt':float('nan')}),('cellular',{'rule':True}),('arnold',{'unknown':1})]:
            with self.assertRaises(ValueError):
                registry.validate(algorithm,p)
        _,info=registry.permutation(16,'logistic',{'r':2,'x0':.5,'burn_in':0})
        self.assertTrue(info['warnings'])
        # 独立逐元胞参考计算，验证 64 位周期边界的规则编号约定。
        import random
        p=registry.validate('cellular',{'burn_in':0})
        state=random.Random(p['seed']).getrandbits(64)
        cells=np.array([(state>>i)&1 for i in range(64)],dtype=np.uint64)
        indices=np.roll(cells,1)*4+cells*2+np.roll(cells,-1)
        expected=sum(((p['rule']>>int(k))&1)<<i for i,k in enumerate(indices))
        self.assertEqual(int(registry._sequence('cellular',1,p)[0]),expected)


class ModularWorkflowTests(unittest.TestCase):
    def setUp(self):
        import test_workspace
        import config
        self.f=test_workspace.WorkspaceTests('run')
        self.f.setUp()
        self.addCleanup(self.f.tearDown)
        for i,path in enumerate(sorted((self.f.source/'Dog').glob('*.png'))):
            Image.fromarray(np.random.default_rng(200+i).integers(0,256,(16,16,3),dtype=np.uint8)).save(path)
        with patch.object(config,'IMAGE_SIZE',32):
            pipeline.import_dataset(self.f.source,validation_ratio=.2)
        self.source=storage.active_dataset()

    def generate(self,algorithm='arnold',parameters=None):
        result=pipeline.run_scramble(algorithm=algorithm,parameters=registry.validate(algorithm,parameters),source_dataset_id=self.source['id'])
        return result['datasets'][0]

    def train_tiny(self,dataset):
        with patch.object(train,'build_model',side_effect=lambda **kwargs:Tiny()), \
             patch.object(registry,'transform',side_effect=AssertionError('训练中不能重复置乱')):
            result=training.run(Job('evaluate',{}),[dataset['id']],epochs=2,batch_size=2,image_size=32,device='cpu',early_stopping=0)
        return result,'bundle:trained_classifier:'+result['experiment_id']

    def wait(self,job):
        deadline=time.monotonic()+60
        while job.to_dict()['status'] in ('pending','running','stopping'):
            if time.monotonic()>deadline:
                self.fail('任务超时')
            time.sleep(.02)
        self.f.manager.list()
        return job.to_dict()

    def test_four_generators_preserve_splits_pixels_and_origin_identity(self):
        before={p:artifacts.sha256(p) for p in Path(self.source['raw_dir']).rglob('*.jpg')}
        for algorithm in registry.SCHEMAS:
            child=self.generate(algorithm)
            self.assertEqual(child['counts'],self.source['counts'])
            self.assertEqual(child['source_dataset'],self.source['id'])
            rows=json.loads(Path(child['split_manifest']).read_text(encoding='utf-8'))
            for row in rows:
                a=np.array(Image.open(row['source']).convert('RGB'))
                b=np.array(Image.open(row['path']).convert('RGB'))
                self.assertTrue(np.array_equal(b,registry.transform(a,algorithm,child['transform']['parameters'])))
                self.assertEqual(row['origin_sha256'],artifacts.sha256(row['source']))
                self.assertEqual(Path(row['path']).suffix,'.png')
        self.assertTrue(all(artifacts.sha256(p)==digest for p,digest in before.items()))
        self.assertEqual(storage.active_dataset()['id'],self.source['id'])

    def test_preview_is_read_only_and_bad_parameters_fail_before_creating_job(self):
        before=len(storage.catalog()['datasets'])
        code,preview=self.f.api('POST','/api/scramble/preview',{'source_dataset_id':self.source['id'],'algorithm':'lorenz'})
        self.assertEqual(code,200)
        self.assertTrue(preview['scrambled'].startswith('data:image/png;base64,'))
        self.assertEqual(len(storage.catalog()['datasets']),before)
        self.assertEqual(self.f.api('POST','/api/scramble',{'algorithm':'logistic','parameters':{'r':5}})[0],422)
        self.assertIsNone(self.f.manager.active())

    def test_dataset_zip_roundtrip_keeps_bytes_and_train_val_test(self):
        child=self.generate('logistic')
        archive=artifacts.dataset_export(child['id'])
        self.addCleanup(archive.unlink,missing_ok=True)
        result=pipeline.import_dataset(archive)
        imported=next(d for d in storage.catalog()['datasets'] if d['id']==result['dataset_id'])
        self.assertEqual(imported['counts'],child['counts'])
        self.assertEqual(imported['transform']['parameters'],child['transform']['parameters'])
        for path in Path(child['raw_dir']).rglob('*.png'):
            self.assertEqual(path.read_bytes(),(Path(imported['raw_dir'])/path.relative_to(child['raw_dir'])).read_bytes())

    def test_training_uses_cached_dataset_and_model_zip_roundtrips(self):
        child=self.generate()
        result,model_id=self.train_tiny(child)
        record=storage.experiment(result['experiment_id'])
        self.assertFalse(record['parameters']['scrambling_during_training'])
        metrics=json.loads((Path(record['results_dir'])/'dataset'/'metrics.json').read_text(encoding='utf-8'))
        self.assertEqual(metrics['test_report']['total'],2)
        archive=artifacts.model_export(model_id)
        self.addCleanup(archive.unlink,missing_ok=True)
        with patch.object(artifacts,'build_model',side_effect=lambda *args,**kwargs:Tiny()):
            imported=artifacts.import_model(Job('import_model',{}),archive)
        metadata=next(m for m in saved_evaluation.model_catalog() if m['id']==imported['model_id'])
        self.assertEqual(artifacts.sha256(metadata['_path']),artifacts.sha256(Path(result['summary'][0]['model_bundle'])/'model.pth'))
        image=next((Path(child['raw_dir'])/'test'/'cat').glob('*.png'))
        original=next(row['source'] for row in json.loads(Path(child['split_manifest']).read_text(encoding='utf-8')) if row['path']==str(image))
        with patch.object(inference,'build_model',side_effect=lambda *args,**kwargs:Tiny()):
            a=inference.predict(Job('evaluate',{}),model_id,image.read_bytes(),device='cpu')
            b=inference.predict(Job('evaluate',{}),model_id,Path(original).read_bytes(),input_mode='original',device='cpu')
        self.assertEqual(a['probabilities'],b['probabilities'])
        self.assertIsNone(a['transform_applied'])
        self.assertEqual(b['transform_applied']['parameters']['iterations'],2)

    def test_batch_evaluation_does_not_transform_prepared_images(self):
        child=self.generate('lorenz')
        _,model_id=self.train_tiny(child)
        with patch.object(saved_evaluation,'build_model',side_effect=lambda *args,**kwargs:Tiny()), \
             patch.object(registry,'transform',side_effect=AssertionError('不应二次置乱')):
            code,response=self.f.api('POST','/api/evaluate/saved',{'model_id':model_id,'dataset_id':child['id'],
                'conditions':'dataset','iterations':[],'device':'cpu'})
            self.assertEqual(code,200)
            job=self.f.manager.get(response['job_id'])
            self.assertEqual(self.wait(job)['status'],'done',job.error)
        self.assertEqual(self.f.api('POST','/api/evaluate/saved',{'model_id':model_id,'dataset_id':child['id'],
                        'conditions':'both','iterations':[2]})[0],422)

    def test_source_identity_blocks_train_image_leaks_across_algorithms(self):
        a=self.generate('arnold')
        b=self.generate('cellular')
        _,model_id=self.train_tiny(a)
        rows=json.loads(Path(b['split_manifest']).read_text(encoding='utf-8'))
        bad_root=self.f.root/'leaky-test'
        origin_rows=[]
        for cls in ('cat','dog'):
            row=next(row for row in rows if row['split']=='train' and row['class']==cls)
            path=bad_root/'test'/cls/'sample.png'
            path.parent.mkdir(parents=True)
            shutil.copy2(row['path'],path)
            origin_rows.append({**row,'path':str(path),'split':'test'})
        manifest=self.f.root/'leaky-manifest.json'
        storage.write_json(manifest,origin_rows)
        metadata=next(m for m in saved_evaluation.model_catalog() if m['id']==model_id)
        from torchvision.datasets import ImageFolder
        with self.assertRaisesRegex(ValueError,'训练或验证'):
            saved_evaluation._audit_test(Job('evaluate',{}),metadata,{'raw_dir':str(bad_root),'split_manifest':str(manifest)},ImageFolder(str(bad_root/'test')))

    def test_stop_generation_removes_only_new_outputs(self):
        child=self.generate()
        before={d['id'] for d in storage.catalog()['datasets']}
        job=self.f.manager.reserve('scramble',{})
        actual=registry.transform
        def stop(*args,**kwargs):
            pixels=actual(*args,**kwargs)
            self.f.manager.request_stop(job.id)
            return pixels
        with patch.object(registry,'transform',side_effect=stop):
            self.f.manager.start(job,lambda j:pipeline.run_scramble(algorithm='lorenz',parameters={},job=j,source_dataset_id=self.source['id']))
            self.assertEqual(self.wait(job)['status'],'cancelled')
        self.assertTrue(job.cleanup_complete)
        self.assertEqual({d['id'] for d in storage.catalog()['datasets']},before)
        self.assertTrue(Path(child['raw_dir']).is_dir())

    def test_model_package_rejects_extra_paths_and_bad_weights(self):
        archive=self.f.root/'unsafe.zip'
        with zipfile.ZipFile(archive,'w') as z:
            z.writestr('../outside','bad')
            z.writestr('config.json','{}')
            z.writestr('model.pth',b'bad')
        with self.assertRaisesRegex(ValueError,'本系统'):
            artifacts.import_model(Job('import_model',{}),archive)

    def test_http_model_download_import_and_single_image_prediction(self):
        import test_workspace
        from urllib.parse import urlencode
        child=self.generate()
        _,model_id=self.train_tiny(child)
        code,payload=asyncio.run(test_workspace.request('GET','/api/models/'+model_id+'/download',raw=True))
        self.assertEqual(code,200)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertIn('model.pth',archive.namelist())
            self.assertIn('training_config.json',archive.namelist())
        with patch.object(artifacts,'build_model',side_effect=lambda *args,**kwargs:Tiny()):
            code,response=asyncio.run(test_workspace.request('POST','/api/models/import?filename=model.zip',payload,'application/zip'))
            self.assertEqual(code,200)
            job=self.f.manager.get(response['job_id'])
            self.assertEqual(self.wait(job)['status'],'done',job.error)
        imported=job.result['model_id']
        image=next((Path(child['raw_dir'])/'test'/'cat').glob('*.png'))
        with patch.object(inference,'build_model',side_effect=lambda *args,**kwargs:Tiny()):
            query=urlencode({'model_id':imported,'device':'cpu','input_mode':'prepared'})
            code,response=asyncio.run(test_workspace.request('POST','/api/predict?'+query,image.read_bytes(),'image/png'))
            self.assertEqual(code,200)
            job=self.f.manager.get(response['job_id'])
            self.assertEqual(self.wait(job)['status'],'done',job.error)
        self.assertIn(job.result['prediction'],('cat','dog'))

    def test_training_rejects_duplicate_images_between_splits(self):
        child=self.generate()
        source=next((Path(child['raw_dir'])/'train'/'cat').glob('*.png'))
        target=next((Path(child['raw_dir'])/'test'/'cat').glob('*.png'))
        shutil.copy2(source,target)
        with self.assertRaisesRegex(ValueError,'清单|重合'):
            training.run(Job('evaluate',{}),[child['id']],epochs=1,image_size=32,device='cpu')


@unittest.skipUnless(torch.cuda.is_available(),'需要 CUDA 环境')
class ModularGpuTests(unittest.TestCase):
    def setUp(self):
        self.case=ModularWorkflowTests('run')
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_real_gpu_cached_training_export_import_and_inference(self):
        child=self.case.generate('logistic')
        result=training.run(Job('evaluate',{}),[child['id']],epochs=1,batch_size=2,image_size=32,device='cuda')
        identity='bundle:trained_classifier:'+result['experiment_id']
        archive=artifacts.model_export(identity)
        self.addCleanup(archive.unlink,missing_ok=True)
        imported=artifacts.import_model(Job('import_model',{}),archive)
        image=next((Path(child['raw_dir'])/'test'/'cat').glob('*.png'))
        prediction=inference.predict(Job('evaluate',{}),imported['model_id'],image.read_bytes(),device='cuda')
        self.assertEqual(prediction['device'],'cuda:0')
        record=storage.experiment(result['experiment_id'])
        self.assertEqual(record['parameters']['training_precision'],'cuda_float16_amp')

    def test_vit_trains_on_gpu_and_cpu_checkpoint_can_be_loaded(self):
        output=self.case.f.root/'vit'
        result=train.run(self.case.source['raw_dir'],output,arch='vit_b_16',epochs=1,batch_size=2,image_size=32,device='cuda')
        self.assertEqual(result['training_precision'],'cuda_float16_amp')
        weights=torch.load(output/'best.pth',map_location='cpu',weights_only=True)
        self.assertTrue(all(value.device.type=='cpu' for value in weights.values()))
        self.assertIn('heads.head.weight',weights)
