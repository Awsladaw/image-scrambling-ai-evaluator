"""单张图片识别及数据预览；与训练和数据生成分别运行。"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from services import storage, saved_evaluation
from src.modeling import build_model
from src.runtime import configure_device, device_metadata
from src.scrambling import registry
from src.task_control import check_cancelled


def png_url(image):
    buffer=io.BytesIO()
    image.save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')


def preview(source_dataset_id,algorithm,parameters,sample_class='cat',sample_index=0):
    source=next((d for d in storage.catalog()['datasets'] if d['id']==source_dataset_id),None)
    if not source or source.get('kind')=='scrambled':
        raise ValueError('请选择原图数据版本')
    files=sorted(p for split in ('test','val','train') for p in (Path(source['raw_dir'])/split/sample_class).glob('*')
                 if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'))
    if not files:
        raise ValueError('该类别没有图片')
    path=files[sample_index%len(files)]
    with Image.open(path) as opened:
        original=opened.convert('RGB')
        pixels=np.array(original)
    output=registry.transform(pixels,algorithm,parameters)
    _,info=registry.permutation(pixels.shape[0],algorithm,parameters)
    return {'original':png_url(original),'scrambled':png_url(Image.fromarray(output)),
            'file':path.name,'class':sample_class,'transform':info,'label':registry.describe(algorithm,info['parameters'])}


def predict(job,model_id,image_bytes,input_mode='prepared',device=None):
    model_info=next((m for m in saved_evaluation.model_catalog() if m['id']==model_id),None)
    if not model_info:
        raise ValueError('模型不存在')
    selected=configure_device(device)
    check_cancelled(job)
    job.set_progress(5,'正在加载模型')
    model=build_model(len(model_info['_classes']),model_info['arch'],image_size=model_info['image_size'])
    model.load_state_dict(torch.load(model_info['_path'],map_location='cpu',weights_only=True))
    model.to(selected).eval().requires_grad_(False)
    prep=model_info['_preprocess']
    with Image.open(io.BytesIO(image_bytes)) as opened:
        if opened.width*opened.height>16000000:
            raise ValueError('图片像素过大')
        image=opened.convert('RGB')
    transform_applied=None
    if input_mode=='original':
        image=transforms.functional.resize(image,list(prep['resize']))
        setting=model_info.get('trained_transform')
        if not setting and model_info['trained_iterations']:
            setting={'algorithm':'arnold','parameters':{'iterations':model_info['trained_iterations']}}
        if setting:
            transform_applied={'algorithm':setting['algorithm'],'parameters':setting['parameters']}
            image=Image.fromarray(registry.transform(np.array(image),**transform_applied))
    elif model_info['input_kind']=='scrambled':
        if image.size!=tuple(prep['resize']):
            raise ValueError('已置乱图片须与模型输入尺寸一致；请选择正确尺寸或改用原图预处理模式')
    else:
        image=transforms.functional.resize(image,list(prep['resize']))
    tensor=transforms.Compose([transforms.ToTensor(),transforms.Normalize(prep['mean'],prep['std'])])(image).unsqueeze(0)
    check_cancelled(job)
    with torch.inference_mode():
        probabilities=model(tensor.to(selected)).float().softmax(1)[0].cpu().tolist()
    values=dict(zip(model_info['_classes'],probabilities))
    result={'prediction':max(values,key=values.get),'probabilities':values,'model_name':model_info['name'],
            'input_mode':input_mode,'transform_applied':transform_applied,'processed_image':png_url(image),**device_metadata(selected)}
    job.set_progress(100,'单图识别完成，未更新模型权重')
    return result
