"""四种明确、可复现的像素位置置换；不将视觉不可辨认等同于密码安全。

Arnold 使用原有整数映射。其余三种使用序列的稳定排序生成像素双射，
RGB 共用索引；Logistic 使用 float64 迭代，Lorenz 使用固定步长 RK4，
元胞自动机使用 64 位周期边界 elementary CA。详见 README 的算法定义。
"""
from functools import lru_cache
import hashlib
import json
import math
import random

import numpy as np

from src.scrambling.arnold import get_permutation, period


def field(label, default, minimum, maximum, step, integer=False):
    return dict(label=label, default=default, min=minimum, max=maximum, step=step, integer=integer)


SCHEMAS = {
    'arnold': {'name': 'Arnold 整数映射', 'description': '按固定矩阵移动像素；224×224 周期为 24，次数越多不一定越难识别。',
        'fields': {'iterations': field('迭代次数', 2, 1, 1000, 1, True)}},
    'logistic': {'name': 'Logistic 序列排序置乱', 'description': '迭代 x←r·x·(1−x)，丢弃预热项，再稳定排序生成位置置换。',
        'fields': {'r': field('控制参数 r', 3.99, .01, 4, .001), 'x0': field('初值 x₀', .314159, .000001, .999999, .000001),
                   'burn_in': field('预热步数', 1000, 0, 10000, 100, True), 'rounds': field('置换轮数', 1, 1, 32, 1, True)}},
    'lorenz': {'name': 'Lorenz 序列排序置乱', 'description': '固定步长 RK4 积分 Lorenz 系统，使用 x 序列排序生成位置置换。',
        'fields': {'sigma': field('σ', 10, .01, 50, .1), 'rho': field('ρ', 28, .01, 100, .1), 'beta': field('β', 8/3, .01, 10, .001),
                   'x0': field('初值 x', 1, -30, 30, .1), 'y0': field('初值 y', 1, -30, 30, .1), 'z0': field('初值 z', 1, -30, 30, .1),
                   'dt': field('积分步长', .01, .0001, .02, .0001), 'burn_in': field('预热步数', 1000, 0, 10000, 100, True),
                   'rounds': field('置换轮数', 1, 1, 32, 1, True)}},
    'cellular': {'name': '元胞自动机序列排序置乱', 'description': '64 个二值元胞、周期边界，按 Wolfram 规则演化；对状态整数稳定排序生成位置置换。',
        'fields': {'rule': field('规则编号', 30, 0, 255, 1, True), 'seed': field('初态种子', 42, 0, 2147483647, 1, True),
                   'burn_in': field('预热步数', 100, 0, 10000, 10, True), 'rounds': field('置换轮数', 1, 1, 32, 1, True)}},
}


def validate(algorithm, parameters=None):
    if algorithm not in SCHEMAS:
        raise ValueError('不支持的置乱算法')
    supplied = parameters or {}
    fields = SCHEMAS[algorithm]['fields']
    if set(supplied) - set(fields):
        raise ValueError('存在未知算法参数：' + ', '.join(sorted(set(supplied)-set(fields))))
    result = {}
    for name, spec in fields.items():
        value = supplied.get(name, spec['default'])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{spec["label"]} 必须是有限数字')
        if not spec['min'] <= value <= spec['max'] or spec['integer'] and int(value) != value:
            raise ValueError(f'{spec["label"]} 应在 {spec["min"]}–{spec["max"]} 之间' + ('，且为整数' if spec['integer'] else ''))
        result[name] = int(value) if spec['integer'] else float(value)
    return result


def presets(algorithm):
    base = validate(algorithm)
    key, values = {'arnold': ('iterations', [2,4,6,8,10,12]), 'logistic': ('r', [3.90,3.95,3.98,3.99,4.0]),
                   'lorenz': ('rho', [24,26,28,30,32]), 'cellular': ('seed', [7,21,42,84,168])}[algorithm]
    return [{**base, key: value} for value in values]


def catalog():
    return {key: {**value, 'presets': presets(key)} for key, value in SCHEMAS.items()}


def variant_key(algorithm, parameters):
    parameters = validate(algorithm, parameters)
    if algorithm == 'arnold':
        return f'arnold_{parameters["iterations"]:02d}'
    digest = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:10]
    return f'{algorithm}_{digest}'


def describe(algorithm, parameters):
    return SCHEMAS[algorithm]['name'] + ' · ' + ', '.join(f'{key}={value:g}' for key, value in parameters.items())


def _lorenz(count, p):
    x, y, z = p['x0'], p['y0'], p['z0']
    dt = p['dt']
    def derivative(a,b,c):
        return p['sigma']*(b-a), a*(p['rho']-c)-b, a*b-p['beta']*c
    sequence = np.empty(count, dtype=np.float64)
    for i in range(count+p['burn_in']):
        a = derivative(x,y,z)
        b = derivative(x+dt*a[0]/2,y+dt*a[1]/2,z+dt*a[2]/2)
        c = derivative(x+dt*b[0]/2,y+dt*b[1]/2,z+dt*b[2]/2)
        d = derivative(x+dt*c[0],y+dt*c[1],z+dt*c[2])
        x,y,z = (v+dt*(aa+2*bb+2*cc+dd)/6 for v,aa,bb,cc,dd in zip((x,y,z),a,b,c,d))
        if not all(math.isfinite(v) and abs(v)<1e8 for v in (x,y,z)):
            raise ValueError('Lorenz 积分发散，请减小步长或调整参数')
        if i>=p['burn_in']:
            sequence[i-p['burn_in']] = x
    return sequence


def _sequence(algorithm, count, p):
    if algorithm == 'lorenz':
        return _lorenz(count,p)
    if algorithm == 'logistic':
        x = p['x0']
        result = np.empty(count, dtype=np.float64)
        for i in range(count+p['burn_in']):
            x = p['r']*x*(1-x)
            if i>=p['burn_in']:
                result[i-p['burn_in']] = x
        return result
    mask = (1<<64)-1
    state = random.Random(p['seed']).getrandbits(64)
    result = np.empty(count, dtype=np.uint64)
    for i in range(count+p['burn_in']):
        left, right = ((state<<1)|(state>>63))&mask, (state>>1)|((state&1)<<63)
        next_state = 0
        for neighborhood in range(8):
            if (p['rule']>>neighborhood)&1:
                next_state |= (left if neighborhood&4 else ~left)&(state if neighborhood&2 else ~state)&(right if neighborhood&1 else ~right)
        state = next_state&mask
        if i>=p['burn_in']:
            result[i-p['burn_in']] = state
    return result


@lru_cache(maxsize=32)
def _permutation(size, algorithm, encoded):
    p = json.loads(encoded)
    if size<2 or size>2048:
        raise ValueError('图片边长应在 2–2048 之间')
    warnings = []
    if algorithm == 'arnold':
        xp,yp = get_permutation(size,p['iterations'])
        permutation = (yp*size+xp).ravel()
        if p['iterations']%period(size)==0:
            warnings.append('当前迭代次数等效于原图，未产生置乱')
        diversity = None
    else:
        sequence = _sequence(algorithm,size*size,p)
        diversity = len(np.unique(sequence))/len(sequence)
        permutation = np.argsort(sequence,kind='stable')
        base = permutation.copy()
        for _ in range(p['rounds']-1):
            permutation = base[permutation]
        if diversity<.95:
            warnings.append(f'序列不同值比例仅 {diversity:.1%}，参数可能产生退化模式')
    permutation = np.asarray(permutation,dtype=np.int64)
    permutation.flags.writeable = False
    info = {'implementation': 'pixel-permutation-v1', 'algorithm':algorithm,'parameters':p,'image_size':size,
            'permutation_sha256':hashlib.sha256(permutation.astype('<i8').tobytes()).hexdigest(),
            'sequence_unique_ratio':diversity,'warnings':warnings}
    return permutation,info


def permutation(size, algorithm, parameters=None):
    p = validate(algorithm,parameters)
    return _permutation(int(size),algorithm,json.dumps(p,sort_keys=True))


def transform(image, algorithm, parameters=None, inverse=False):
    array = np.asarray(image)
    if array.ndim not in (2,3) or array.shape[0]!=array.shape[1]:
        raise ValueError('置乱输入必须为方形灰度或 RGB 图片')
    index,_ = permutation(array.shape[0],algorithm,parameters)
    flat = array.reshape((len(index),)+array.shape[2:])
    if inverse:
        return flat[index].reshape(array.shape).copy()
    result = np.empty_like(flat)
    result[index] = flat
    return result.reshape(array.shape)
