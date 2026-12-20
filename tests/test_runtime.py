"""设备回退、显式设备校验，以及可用时的真实 CUDA 训练/评估回归。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.runtime import resolve_device, configure_device, TrainingPrecision, cpu_state_dict


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_falls_back_but_explicit_cuda_fails_without_gpu(self):
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(str(resolve_device('auto')), 'cpu')
            self.assertEqual(str(resolve_device('cpu')), 'cpu')
            with self.assertRaisesRegex(ValueError, '不可用'):
                resolve_device('cuda')

    def test_gpu_selection_and_invalid_device(self):
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=2):
            self.assertEqual(str(resolve_device('auto')), 'cuda:0')
            self.assertEqual(str(resolve_device('cuda:1')), 'cuda:1')
            with self.assertRaises(ValueError):
                resolve_device('cuda:2')
        with self.assertRaises(ValueError):
            resolve_device('unexpected')

    def test_unavailable_cuda_api_rejects_before_creating_job(self):
        import test_workspace
        fixture = test_workspace.WorkspaceTests('run')
        fixture.setUp()
        try:
            with patch('torch.cuda.is_available', return_value=False):
                status, body = fixture.api('POST', '/api/evaluate', {'device': 'cuda'})
                self.assertEqual(status, 422)
                self.assertIn('不可用', body['detail'])
                self.assertIsNone(fixture.manager.active())
                self.assertEqual(fixture.manager.list(), [])
                self.assertFalse(fixture.api('GET', '/api/status')[1]['runtime']['cuda_available'])
        finally:
            fixture.tearDown()


@unittest.skipUnless(torch.cuda.is_available(), '当前环境没有 CUDA；CUDA 环境下运行实际 GPU 检查')
class CudaIntegrationTests(unittest.TestCase):
    def setUp(self):
        import test_workspace
        self.fixture = test_workspace.WorkspaceTests('run')
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        configure_device('cuda')

    def test_adaptive_amp_updates_weights_and_exports_cpu_weights(self):
        from services.adaptive_scramble import build_optimizer, train_epoch, evaluate
        _, _, _, Tiny = self.fixture.saved_model_fixture()
        model = Tiny().to('cuda', memory_format=torch.channels_last)
        before = model.features[0].weight.detach().clone()
        optimizer = build_optimizer(model, .001, .01, .01)
        precision = TrainingPrecision('cuda')
        batches = [(torch.randn(4, 3, 16, 16), torch.tensor([0, 1, 0, 1]))]
        devices = []
        hook = model.register_forward_pre_hook(lambda m, args: devices.append(args[0].device.type))
        for _ in range(2):
            result = train_epoch(model, batches, optimizer, lambda *args: None, precision=precision)
            self.assertTrue(torch.isfinite(torch.tensor(result['loss'])))
        logits, labels, loss = evaluate(model, batches)
        hook.remove()
        self.assertEqual(set(devices), {'cuda'})
        self.assertTrue(precision.scaler.is_enabled())
        self.assertFalse(torch.equal(before, model.features[0].weight))
        self.assertEqual(logits.device.type, 'cpu')
        self.assertEqual(labels.device.type, 'cpu')
        exported = cpu_state_dict(model)
        self.assertTrue(all(value.device.type == 'cpu' for value in exported.values()))
        cpu_model = Tiny().eval()
        cpu_model.load_state_dict(exported)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(cpu_model(batches[0][0]), logits, atol=1e-5, rtol=1e-4))

    def test_scratch_resnet_training_and_checkpoint_roundtrip_on_gpu(self):
        from src import train
        dataset = self.fixture.import_data()
        output = self.fixture.root / 'gpu-scratch'
        result = train.run(dataset['raw_dir'], output, arch='resnet18', epochs=1,
                           batch_size=2, image_size=32, device='cuda')
        self.assertEqual(result['device'], 'cuda:0')
        self.assertEqual(result['training_precision'], 'cuda_float16_amp')
        self.assertTrue(0 <= result['best_test_acc'] <= 1)
        weights = torch.load(output / 'best.pth', map_location='cpu', weights_only=True)
        self.assertTrue(all(value.device.type == 'cpu' for value in weights.values()))

    def test_saved_model_api_uses_gpu_preserves_source_and_exports_metrics(self):
        from services import saved_evaluation, storage
        from services.frozen_scramble import sha256
        dataset, bundle, model_id, Tiny = self.fixture.saved_model_fixture()
        digest = sha256(bundle / 'model.pth')
        devices = []
        model = Tiny()
        hook = model.register_forward_pre_hook(lambda m, args: devices.append(args[0].device.type))
        try:
            with patch.object(saved_evaluation, 'build_model', return_value=model):
                status, response = self.fixture.api('POST', '/api/evaluate/saved', {
                    'model_id': model_id, 'dataset_id': dataset['id'], 'conditions': 'both',
                    'iterations': [2], 'batch_size': 2, 'device': 'cuda'})
                self.assertEqual(status, 200)
                job = self.fixture.manager.get(response['job_id'])
                self.assertEqual(self.fixture.wait(job)['status'], 'done', job.error)
        finally:
            hook.remove()
        self.assertEqual(set(devices), {'cuda'})
        self.assertEqual(sha256(bundle / 'model.pth'), digest)
        record = storage.experiment(job.result['experiment_id'])
        self.assertEqual(record['parameters']['device'], 'cuda:0')
        self.assertEqual(record['parameters']['evaluation_precision'], 'float32')

    def test_original_feature_extraction_uses_gpu_and_head_stays_on_cpu(self):
        from services.strong_original import _features, fit_head
        from services.job_manager import Job
        from torch import nn
        backbone = nn.Sequential(nn.Flatten(), nn.Linear(12, 4)).to('cuda').eval()
        batches = [(torch.randn(4, 3, 2, 2), torch.tensor([0, 1, 0, 1]))]
        features, labels = _features(backbone, batches, Job('evaluate', {}), 0, 100, 'GPU 特征测试')
        self.assertEqual(features.device.type, 'cpu')
        head, _ = fit_head(features.clone(), labels.clone(), .1, max_iter=3)
        self.assertEqual(next(head.parameters()).device.type, 'cpu')
        with torch.inference_mode():
            self.assertTrue(torch.isfinite(head(features)).all())

    def test_specialized_training_and_frozen_evaluation_export_portable_models(self):
        from services import strong_original, adaptive_scramble, frozen_scramble, pipeline, storage
        from services.job_manager import Job
        from services.frozen_scramble import sha256
        # 在临时数据上完整走过原图调参、固定模型评估、GPU 微调和导出；不下载预训练权重。
        _, _, _, Tiny = self.fixture.saved_model_fixture()
        with patch.object(config, 'IMAGE_SIZE', 224):
            pipeline.import_dataset(self.fixture.source, validation_ratio=.2)
        dataset = storage.active_dataset()
        raw = Path(dataset['raw_dir'])
        manifest = [{'path': str(path), 'source': str(path), 'split': path.parent.parent.name,
                     'sha256': sha256(path)} for path in raw.rglob('*.jpg')]
        manifest_path = self.fixture.root / 'manifest.json'
        storage.write_json(manifest_path, manifest)
        dataset = storage.update_dataset(dataset['id'], split_manifest=str(manifest_path))
        original_hub = torch.hub.get_dir()
        self.addCleanup(torch.hub.set_dir, original_hub)
        with patch.object(strong_original, '_prepare_dataset', return_value=dataset), \
             patch.object(strong_original.models, 'resnet18', side_effect=lambda **kwargs: Tiny()):
            original = strong_original.run(Job('evaluate', {}), device='cuda')
        bundle = Path(original['model_bundle'])
        digest = sha256(bundle / 'model.pth')
        with patch.object(frozen_scramble.models, 'resnet18', side_effect=lambda **kwargs: Tiny()), \
             patch.object(frozen_scramble, '_plot'):
            fixed = frozen_scramble.run(Job('evaluate', {}), iterations=[2], device='cuda')
        self.assertTrue(fixed['model_unchanged'])
        with patch.object(adaptive_scramble.models, 'resnet18', side_effect=lambda **kwargs: Tiny()):
            trained = adaptive_scramble.run(Job('evaluate', {}), epochs=1, batch_size=2, device='cuda')
        self.assertEqual(sha256(bundle / 'model.pth'), digest)
        exported = Path(trained['model_bundle'])
        weights = torch.load(exported / 'model.pth', map_location='cpu', weights_only=True)
        self.assertTrue(all(value.device.type == 'cpu' for value in weights.values()))
        record = storage.experiment(trained['experiment_id'])
        self.assertEqual(record['parameters']['device'], 'cuda:0')
        checkpoint = torch.load(Path(record['results_dir']).parent / 'last_checkpoint.pth',
                                map_location='cpu', weights_only=True)
        self.assertTrue(checkpoint['grad_scaler'])
        self.assertEqual(len(checkpoint['cuda_rng_state']), torch.cuda.device_count())


if __name__ == '__main__':
    unittest.main(verbosity=2)
