# 从 PyTorch 自带的 TensorBoard 工具里 # 导入一个“写日志”的类：SummaryWriter
from torch.utils.tensorboard import SummaryWriter
import torch
import os
import shutil

# 设置日志保存的文件夹路径
board_dir = "tensorboard"
# 删除旧日志 避免叠加显示旧日志
if os.path.exists(board_dir):
    shutil.rmtree(board_dir)

# 创建一个 TensorBoard 日志写入器
writer = SummaryWriter(board_dir)

# 用一个 for 循环来“假装训练过程”
# step 可以理解为：第几步训练（x 轴）
for step in range(100):
    # 构造一个假的 loss , step 越大，loss 越小，看起来像在“收敛”
    loss = 1.0 / (step + 1)
    # 构造一个假的 hash code # torch.randn(128) 表示：生成一个长度为 128 的随机向量
    hash_code = torch.randn(128)

    # 向 TensorBoard 里写入一条“标量曲线”
    # "loss/demo" 是这条曲线的名字（可以随便取，但要有层次）
    # loss 是 y 轴的值
    # step 是 x 轴的值
    writer.add_scalar("loss/demo", loss, step)

    # 向 TensorBoard 里写入一个“直方图”
    # 用来看 hash_code 这些值的分布情况
    # TensorBoard 会在不同 step 下显示分布变化
    writer.add_histogram("hash/demo", hash_code, step)


# 一定要关闭 writer
# 否则有些数据可能不会真正写入磁盘
writer.close()








