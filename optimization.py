# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HugginFace Inc. team.
# 版权声明：代码来自Google AI Language Team和HuggingFace Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch optimization for BERT model."""
# 这是为BERT模型专门设计的PyTorch优化器

import math  # 数学函数库，用于余弦退火等计算
import torch  # PyTorch主库
from torch.optim import Optimizer  # 导入PyTorch优化器基类
from torch.optim.optimizer import required  # 必需参数标记
from torch.nn.utils import clip_grad_norm_  # 梯度裁剪函数
import logging  # 日志记录模块

logger = logging.getLogger(__name__)  # 获取当前模块的日志记录器


# ============= 学习率调度函数 =============

def warmup_cosine(x, warmup=0.002):
    """
    余弦退火预热调度器
    参数:
        x: 当前训练步数占总步数的比例 [0,1]
        warmup: 预热步数占总步数的比例，默认0.002（即0.2%的步数用于预热）
    返回:
        学习率缩放因子
    """
    if x < warmup:
        # 预热阶段：线性增长
        return x / warmup
    # 预热后：余弦衰减，从1到0
    return 0.5 * (1.0 + math.cos(math.pi * x))


def warmup_constant(x, warmup=0.002):
    """
    恒定学习率预热调度器
    预热阶段线性增长，之后保持为1
    """
    if x < warmup:
        # 预热阶段：线性增长
        return x / warmup
    # 预热后：保持为1
    return 1.0


def warmup_linear(x, warmup=0.002):
    """
    线性衰减预热调度器
    预热阶段线性增长，之后线性衰减到0
    """
    if x < warmup:
        # 预热阶段：线性增长
        return x / warmup
    # 预热后：线性衰减到0
    return max((x - 1.) / (warmup - 1.), 0)


# 调度器名称到函数的映射字典
SCHEDULES = {
    'warmup_cosine': warmup_cosine,  # 余弦退火
    'warmup_constant': warmup_constant,  # 恒定学习率
    'warmup_linear': warmup_linear,  # 线性衰减
}


class BertAdam(Optimizer):
    """
    为BERT模型设计的Adam优化器，包含权重衰减修复

    核心特点：
    1. 权重衰减与梯度计算分离（修正了Adam中权重衰减的问题）
    2. 支持学习率预热
    3. 支持多种学习率调度策略
    4. 支持梯度裁剪

    参数说明:
        params: 要优化的模型参数
        lr: 学习率，必需参数【当某个参数组没有单独设置lr时，可以使用这个默认值。】
        warmup: 预热步数占总步数的比例，-1表示无预热，默认-1
        t_total: 总训练步数，-1表示恒定学习率，默认-1
        schedule: 学习率调度策略，可选'warmup_cosine'/'warmup_constant'/'warmup_linear'，默认'warmup_linear'
        b1: Adam的beta1参数（一阶矩衰减率），默认0.9
        b2: Adam的beta2参数（二阶矩衰减率），默认0.999
        e: Adam的epsilon参数（数值稳定项），默认1e-6
        weight_decay: 权重衰减系数，默认0.01
        max_grad_norm: 梯度裁剪的最大范数，-1表示不裁剪，默认1.0
    """

    def __init__(self, params, lr=required, warmup=-1, t_total=-1, schedule='warmup_linear',
                 b1=0.9, b2=0.999, e=1e-6, weight_decay=0.01,
                 max_grad_norm=1.0):
        # 参数合法性验证
        if lr is not required and lr < 0.0:
            raise ValueError("Invalid learning rate: {} - should be >= 0.0".format(lr))
        if schedule not in SCHEDULES:
            raise ValueError("Invalid schedule parameter: {}".format(schedule))
        if not 0.0 <= warmup < 1.0 and not warmup == -1:
            raise ValueError("Invalid warmup: {} - should be in [0.0, 1.0[ or -1".format(warmup))
        if not 0.0 <= b1 < 1.0:
            raise ValueError("Invalid b1 parameter: {} - should be in [0.0, 1.0[".format(b1))
        if not 0.0 <= b2 < 1.0:
            raise ValueError("Invalid b2 parameter: {} - should be in [0.0, 1.0[".format(b2))
        if not e >= 0.0:
            raise ValueError("Invalid epsilon value: {} - should be >= 0.0".format(e))

        # 设置默认参数
        defaults = dict(lr=lr, schedule=schedule, warmup=warmup, t_total=t_total,
                        b1=b1, b2=b2, e=e, weight_decay=weight_decay,
                        max_grad_norm=max_grad_norm)
        super(BertAdam, self).__init__(params, defaults)

    def get_lr(self):
        """
        获取当前的学习率值

        返回:
            当前所有参数的学习率列表
        """
        lr = []
        for group in self.param_groups:  # 遍历参数组
            for p in group['params']:  # 遍历每个参数
                # if p.grad is None:  # 跳过没有梯度的参数
                #     continue
                if p.requires_grad is None:  # 【跳过不需要梯度的参数，一开始所有参数都没有梯度】
                    continue
                state = self.state[p]  # 获取参数的状态
                if len(state) == 0:  # 如果状态未初始化
                    # return [0]
                    lr.append(0) # 初始化学习率为0【还没开始学，第0步】
                    break  # 【每个组只获取一次即可】
                if group['t_total'] != -1:  # 如果设置了总步数
                    schedule_fct = SCHEDULES[group['schedule']]  # 获取调度函数
                    # 计算当前步数占总步数的比例
                    progress = state['step'] / group['t_total']
                    # 计算学习率缩放因子
                    lr_scheduled = group['lr'] * schedule_fct(progress, group['warmup'])
                else:
                    lr_scheduled = group['lr']  # 恒定学习率
                lr.append(lr_scheduled)
                break # 【每个组只获取一次即可】
        return lr

    def step(self, closure=None):
        """
        执行单步优化

        参数:
            closure: 可选的闭包函数，重新评估模型并返回损失
        返回:
            损失值（如果提供了closure）
        """
        loss = None
        if closure is not None:
            loss = closure()  # 计算损失

        # 遍历所有参数组
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:  # 跳过没有梯度的参数
                    continue
                grad = p.grad.data  # 获取梯度数据
                if grad.is_sparse:
                    raise RuntimeError('Adam does not support sparse gradients, please consider SparseAdam instead')

                state = self.state[p]  # 获取参数的状态

                # 状态初始化
                if len(state) == 0:
                    state['step'] = 0  # 步数计数器
                    # 一阶矩（均值）的指数移动平均【m记录方向】
                    state['next_m'] = torch.zeros_like(p.data)
                    # 二阶矩（方差）的指数移动平均【v记录速度】
                    state['next_v'] = torch.zeros_like(p.data)

                # 获取状态变量
                next_m, next_v = state['next_m'], state['next_v']
                beta1, beta2 = group['b1'], group['b2']

                # ===== 梯度裁剪 =====
                # 防止梯度爆炸，将梯度范数限制在max_grad_norm内
                # 梯度1 = 30
                # 梯度2 = 40
                # 总范数 = √(30² + 40²) = 50
                # clip_coef = 1.0 / 50 = 0.02
                # 裁剪后：
                # 梯度1 = 30 × 0.02 = 0.6
                # 梯度2 = 40 × 0.02 = 0.8
                # 总范数 = √(0.6² + 0.8²) = 1.0（正好）
                if group['max_grad_norm'] > 0:
                    clip_grad_norm_(p, group['max_grad_norm'])

                # ===== 更新一阶矩和二阶矩 =====
                # 一阶矩：m_t = β1 * m_{t-1} + (1-β1) * g_t
                # 【0.9是β1，表示90%保留历史方向，10%采纳新方向 作用：如果一直往一个方向走，速度会越来越快（惯性）】
                next_m.mul_(beta1).add_(grad, alpha=1 - beta1)
                # 二阶矩：v_t = β2 * v_{t-1} + (1-β2) * g_t^2
                # 【0.999是β2，表示99.9%保留历史，0.1%采纳新信息 作用：如果某个方向梯度一直很大，说明很陡，步长要小一些】
                next_v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # ===== 计算参数更新量 =====
                # 标准 Adam 偏差修正，避免训练初期一阶/二阶矩估计偏小。
                step_num = state['step'] + 1
                bias_correction1 = 1 - beta1 ** step_num
                bias_correction2 = 1 - beta2 ** step_num
                m_hat = next_m / bias_correction1
                v_hat = next_v / bias_correction2
                update = m_hat / (v_hat.sqrt() + group['e'])
                # 原版 BertAdam 不进行一阶矩和二阶矩的偏差修正
                # update = next_m / (next_v.sqrt() + group['e'])

                # ===== 权重衰减（Adam修正版）=====
                # 重要：在Adam中，权重衰减不应与动量混合
                # 这里采用解耦的权重衰减方式
                # 权重衰减 = 让权重不要太大（防止过拟合）
                # 比喻：你下山时，还要受到一个"回到原点"的拉力，防止你走得太偏（过拟合）。
                # 为什么不在损失里加？
                # 在损失里加：惩罚和动量混在一起
                # 在这里加：惩罚独立，不影响动量计算（更干净）
                if group['weight_decay'] > 0.0:
                    update += group['weight_decay'] * p.data

                # ===== 学习率调度 =====
                if group['t_total'] != -1:
                    schedule_fct = SCHEDULES[group['schedule']]
                    # 计算当前进度：已完成步数/总步数
                    progress = state['step'] / group['t_total']
                    # 计算当前学习率 = 基础学习率 × 调度因子
                    lr_scheduled = group['lr'] * schedule_fct(progress, group['warmup'])
                else:
                    lr_scheduled = group['lr']

                # ===== 更新参数 =====
                # 参数更新：θ = θ - lr × update
                update_with_lr = lr_scheduled * update
                p.data.add_(-update_with_lr)

                # 步数加1
                state['step'] += 1

        return loss  # 返回损失值
