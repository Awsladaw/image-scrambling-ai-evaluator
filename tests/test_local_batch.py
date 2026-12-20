"""Validation isolation, real optimizer/RNG resume, and local batch persistence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config
from src import train
from src.task_control import JobCancelled
from services import batch_training, dataset_preparation, storage
from services.job_manager import Job
from services.job_manager import JobManager


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Flatten(),nn.Linear(3*8*8,8),nn.Dropout(.25),nn.Linear(8,2))
    def forward(self,x):
        return self.layers(x)


class ValidationResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.data=self.root/'images'
        for split,n in [('train',3),('val',1)]:
            for cls in ['cat','dog']:
                folder=self.data/split/cls
                folder.mkdir(parents=True)
                for i in range(n):
                    seed=10*(split=='val')+100*(cls=='dog')+i
                    Image.fromarray(np.random.default_rng(seed).integers(0,256,(8,8,3),dtype=np.uint8)).save(folder/f'{i}.png')

    def fit(self,out,**extra):
        return train.run(self.data,out,arch='resnet18',epochs=3,batch_size=2,lr=.001,optimizer='adamw',
                         image_size=8,num_workers=0,device='cpu',seed=17,validation_only=True,checkpoint=True,**extra)

    def test_validation_candidates_do_not_construct_test_loader(self):
        with patch.object(train,'build_model',side_effect=lambda **kw:Small()), \
             patch.object(train,'get_dataloaders',side_effect=AssertionError('test loader was requested')):
            result=self.fit(self.root/'candidate')
        self.assertIsNone(result['best_test_acc'])
        self.assertFalse(result['test_evaluated_once'])
        self.assertEqual(result['history']['test_acc'],[])
        self.assertTrue((self.root/'candidate/last_checkpoint.pth').is_file())

    def test_resume_restores_optimizer_and_rng_exactly_at_epoch_boundary(self):
        with patch.object(train,'build_model',side_effect=lambda **kw:Small()):
            self.fit(self.root/'uninterrupted')
            calls={'validation':0}
            real_evaluate=train.evaluate
            def evaluate(*args,**kwargs):
                result=real_evaluate(*args,**kwargs)
                calls['validation']+=1
                return result
            def cancel():
                if calls['validation']>=2:
                    raise JobCancelled('simulate stop after second completed epoch')
            with patch.object(train,'evaluate',side_effect=evaluate):
                with self.assertRaises(JobCancelled):
                    self.fit(self.root/'resumed',cancel_callback=cancel)
            checkpoint=torch.load(self.root/'resumed/last_checkpoint.pth',weights_only=True,map_location='cpu')
            self.assertEqual(checkpoint['completed_epochs'],2)
            self.fit(self.root/'resumed',resume=True)
        a=torch.load(self.root/'uninterrupted/last_checkpoint.pth',weights_only=True,map_location='cpu')
        b=torch.load(self.root/'resumed/last_checkpoint.pth',weights_only=True,map_location='cpu')
        self.assertEqual(a['history'],b['history'])
        for key in a['model']:
            self.assertTrue(torch.equal(a['model'][key],b['model'][key]),key)
        self.assertEqual(a['optimizer']['param_groups'],b['optimizer']['param_groups'])
        for key in a['optimizer']['state']:
            for name,value in a['optimizer']['state'][key].items():
                if isinstance(value,torch.Tensor):
                    self.assertTrue(torch.equal(value,b['optimizer']['state'][key][name]))


class LocalBatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.patcher=patch.multiple(config,DATA_ROOT=self.root/'data',RAW_DIR=self.root/'data/raw',
            MODEL_DIR=self.root/'models',RESULTS_DIR=self.root/'results',UPLOAD_DIR=self.root/'data/uploads',
            SCRAMBLED_DIR=self.root/'data/scrambled',IMAGE_SIZE=224,DEVICE='cpu')
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def make_source(self,with_val=True,size=224):
        raw=config.RAW_DIR
        rows=[]
        splits=[('train',3),('val',1),('test',1)] if with_val else [('train',5),('test',3)]
        counter=0
        for split,n in splits:
            for label in ['cat','dog']:
                folder=raw/split/label
                folder.mkdir(parents=True)
                for i in range(n):
                    pixels=np.random.default_rng(counter).integers(0,256,(size,size,3),dtype=np.uint8)
                    counter+=1
                    target=folder/f'{split}_{i}.png'
                    Image.fromarray(pixels).save(target)
                    sha=hashlib.sha256(target.read_bytes()).hexdigest()
                    rows.append({'path':str(target),'source':str(target),'split':split,'class':label,'sha256':sha,'origin_sha256':sha})
        dataset={'id':'source','name':'source','kind':'original','status':'ready','raw_dir':str(raw),'counts':storage.counts(raw),
                 'image_size':size,'split_manifest':str(self.root/'source-manifest.json'),'scrambled_dir':None,'active_experiment':None}
        storage.write_json(dataset['split_manifest'],rows)
        storage.write_json(config.DATA_ROOT/'catalog.json',{'datasets':[dataset],'active_dataset':'source'})
        return dataset

    def test_stage_commit_keeps_batch_stoppable_and_reports_retained_checkpoints(self):
        manager=JobManager(state_file=config.DATA_ROOT/'jobs.json')
        job=manager.reserve('evaluate',{'training_mode':'local_batch'})
        job.status='running'
        stage=batch_training.Stage(job,0,5,'stage')
        stage.begin_commit()
        self.assertTrue(job.to_dict()['can_stop'])
        manager.request_stop(job.id)
        with self.assertRaises(JobCancelled):
            stage.check_cancelled()
        marker=config.MODEL_DIR/'trained_classifier/previous/model.pth'
        marker.parent.mkdir(parents=True)
        marker.write_bytes(b'completed previous model')
        manager.finish(job,error=JobCancelled('stop'))
        self.assertTrue(marker.is_file())
        self.assertIsNone(job.to_dict()['cleanup_complete'])
        self.assertIn('断点',job.to_dict()['message'])

    def test_clean_split_excludes_label_conflicts_and_preserves_original(self):
        source=self.make_source(False,8)
        # Add one same-class duplicate and one cross-label conflicting image.
        import shutil
        cat=next((config.RAW_DIR/'train/cat').glob('*.png'))
        shutil.copy2(cat,config.RAW_DIR/'test/cat/duplicate.png')
        dog=next((config.RAW_DIR/'train/dog').glob('*.png'))
        shutil.copy2(dog,config.RAW_DIR/'test/cat/conflict.png')
        before={str(p):p.read_bytes() for p in config.RAW_DIR.rglob('*.png')}
        prepared=dataset_preparation.prepare(source)
        self.assertIn('val',prepared['counts'])
        report=json.loads(Path(prepared['preparation_report']).read_text(encoding='utf-8'))
        self.assertNotEqual(prepared['id'],'source')
        for path,data in before.items():
            self.assertEqual(Path(path).read_bytes(),data)
        from services.training import audit_splits
        audit_splits(None,prepared)

    def test_five_condition_batch_selects_validation_lr_and_publishes_only_formal_models(self):
        source=self.make_source()
        seen=[]
        def fake_train(data_dir,out_dir,**kw):
            self.assertTrue(kw['checkpoint'])
            out=Path(out_dir)
            out.mkdir(parents=True,exist_ok=True)
            seen.append(kw)
            if kw['validation_only'] if 'validation_only' in kw else False:
                self.assertFalse((Path(data_dir)/'test').exists())
            torch.save({'weight':torch.ones(1)},out/'best.pth')
            value=.9 if kw['lr']==.0003 else .6
            result={'arch':'resnet18','classes':['cat','dog'],'best_epoch':1,'completed_epochs':1,
                'best_validation_acc':value,'best_test_acc':None if kw.get('validation_only') else .75,
                'test_report':{} if kw.get('validation_only') else {'accuracy':.75,'macro_f1':.7},'history':{},'seed':kw['seed']}
            storage.write_json(out/'metrics.json',result)
            return result
        def fake_eval(job,*args,**kw):
            self.assertEqual(kw['input_mode'],'prepared')
            return {'summary':[{'test_report':{'accuracy':.5,'macro_f1':.5}}]}
        from src import runtime
        with patch.object(runtime,'configure_device',return_value=torch.device('cpu')), \
             patch.object(batch_training.train,'run',side_effect=fake_train), \
             patch.object(batch_training.saved_evaluation,'run',side_effect=fake_eval):
            result=batch_training.run(Job('evaluate',{'training_mode':'local_batch'}),source['id'],epochs=2)
        self.assertEqual(result['formal_models'],5)
        self.assertEqual(result['selected_lr'],.0003)
        self.assertEqual(len(seen),20)
        state=json.loads((Path(result['batch_root'])/'state.json').read_text(encoding='utf-8'))
        self.assertEqual(len(state['pilots']),15)
        self.assertEqual(len(state['cross_evaluation']),20)
        self.assertEqual(len(storage.experiments()),5)
        self.assertEqual(len(list(config.MODEL_DIR.rglob('model.pth'))),5)
        self.assertEqual(len(json.loads((Path(result['batch_root'])/'summary.json').read_text(encoding='utf-8'))['rows']),25)
        # A completed batch can be reopened without silently retraining or duplicating models.
        with patch.object(runtime,'configure_device',return_value=torch.device('cpu')), \
             patch.object(batch_training.train,'run',side_effect=AssertionError('completed model retrained')), \
             patch.object(batch_training.saved_evaluation,'run',side_effect=AssertionError('completed test repeated')):
            reopened=batch_training.run(Job('evaluate',{'training_mode':'local_batch'}),source['id'],epochs=2,
                                       resume_batch_id=result['batch_id'])
        self.assertEqual(reopened['formal_models'],5)


if __name__=='__main__':
    unittest.main()
