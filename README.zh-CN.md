[English](README.md) | **简体中文**

# CMHCP

CMHCP（Cross-Modal Hashing via Classification and Projection）是一个监督式图文跨模态哈希项目。该方法使用 CLIP ViT-B/32 提取图像和文本特征，将哈希编码分解为语义分类与标签投影，并在共享汉明空间中完成 Image-to-Text 和 Text-to-Image 检索。

## 写在前面

由于项目是从头构建且探索发展，代码不可避免地存在冗余以及错误。

数据集的生成和统一对比评估应该见另外的代码库。

论文核心实验部分代码以及mAP@ALL真实可复现，其余模块、功能和结果仅作参考，后续完善见未来工作。

## 方法流程

| 阶段 | 训练内容 |
| --- | --- |
| Stage 1 | 训练 CLIP 编码器和模态专属分类适配器，生成连续多标签预测 |
| Stage 2 | 使用真实多热标签独立训练共享标签投影器 |
| Stage 3 | 在完整分类-投影路径上校准标签投影器，使其适应连续多标签预测 |

推理时不需要真实标签，仅依次执行分类和投影并量化为二值码。



## 主要目录

- `main.py`：训练、测试与离线评估入口。

- `config.py`：数据、阶段、超参数和输出路径配置。

- `load_data_to_clip.py`：数据读取、固定划分与 DataLoader。

- `trainer.py`：三阶段训练、验证与检查点管理。

- `model.py`、`loss.py`：模型与损失函数。

- `evaluation_metric.py`：mAP、Precision、Recall 和 PR 曲线评价。

- `paper_experiments/`：论文主实验、消融和超参数脚本。

- `app/`：跨模态检索演示。



## 环境

【Linux/CUDA 12.1】

```bash
# conda 使用清华源；也可以换成默认源：conda config --add channels defaults
# conda config --remove-key channels
# conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
# conda config --set show_channel_urls yes
# conda config --show channels

# pip 使用阿里云源
# pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
# pip config list

# 清除缓存
# conda clean -a -y
# pip cache purge

# 创建环境；环境名 cmr 可以按需要替换
conda create -n cmr python=3.10 -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate cmr

# PyTorch 2.5.1 + CUDA 12.1
# 官方 pip wheel：有时下载较慢
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 上海交大源
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu121/

# 阿里云源【推荐】
# pip install -f https://mirrors.aliyun.com/pytorch-wheels/cu121/ "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" "torchaudio==2.5.1+cu121"

# 统一层和各 baseline 常用 Python 包
# pip install pyyaml tqdm ftfy regex numpy scipy pillow scikit-learn tensorboard openpyxl pytorch-metric-learning pandas flask flask_cors requests

# 如已准备 requirements.txt，也可以统一安装
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple -f https://mirrors.aliyun.com/pytorch-wheels/cu121/

# 导出当前环境依赖
# pip freeze > requirements.txt

# 删除环境
# conda deactivate
# conda remove -n cmr --all -y

# 再次清除缓存
conda clean -a -y
# pip cache purge
```

【注：不需要完全一样的环境，一般都是可以复现的。如果已有torch环境，可以直接运行测试根据系统提示安装必要的包，然后看看和结果能否对得上。】



## 数据

预处理数据默认位于：

```text
pkl_dataset/mirflickr25k.pkl
pkl_dataset/nuswide.pkl
pkl_dataset/coco2017.pkl
```

相对于项目根目录，图像目录分别默认为 `raw_dataset/mirflickr25k`、`raw_dataset/nuswide` 和 `raw_dataset/coco2017`，两个 `R20k` 变体复用对应基础数据集；请将原始图像放入这些目录，或在 `config.py` 中修改 `images_dir`。

默认划分使用随机种子 0：查询集包含 5,000 个样本，训练集包含检索集中的 10,000 个样本，检索集使用其余全部样本；`R20k` 变体将检索集限制为 20,000 个样本。

## 运行项目

注：clip会自动默认下载到缓存，更多配置查看或修改config。--为可选项，默认也有，不一定要加。

```python
# 三阶段训练
python main.py --mode=train --dataset=mirflickr25k --hash_dim=16

# 加载 Stage 3 权重，测试并生成 eval_16bit.pkl
python main.py --mode=test --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0

# 基于 eval_16bit.pkl 计算 mAP、PR 等离线指标
python main.py --mode=eval --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0
```



## 论文实验

正式实验脚本位于 `paper_experiments/`：

```bash
python -m paper_experiments.run_main_results
python -m paper_experiments.run_stage_ablation
python -m paper_experiments.run_hyperparameter_analysis
```

执行全部脚本或仅检查调度命令：

```bash
python -m paper_experiments.run_all
python -m paper_experiments.run_all --dry-run
```

这些脚本当前设置 `DELETE_PTH_AFTER_EXP = 1`，实验结束后会删除权重文件。若需要保留检查点，请在运行前将其改为 `0`。结果可使用以下命令汇总：

```bash
python summarize_train_xlsx.py --root results/paper/main_results
```

## Web Demo

Web Demo 目前只针对 MIRFlickr-25K：

```bash
# python main.py --mode=test 之后，会将模型保存到 app/app_model
python app/hash_database.py # 构建数据库
python app/CMRAPP.py # 启动应用，默认服务端口为 5000。
```

如果在云服务器上运行，可以在本地终端运行下面指令这样就可以本地体验了。

```bash
# 首次使用时，在“管理员 PowerShell”中安装 OpenSSH 客户端
Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0

# 将 SSH 临时加入当前 PowerShell 的环境变量
# 如果 ssh -V 已能正常运行，可以跳过此行
$env:Path += ";C:\Windows\System32\OpenSSH"

# 将本机 5000 端口转发到远程 Flask 服务的 5000 端口
# SSH_PORT 是服务器提供的 SSH 登录端口，与 Flask 的 5000 端口不同
ssh -L 5000:127.0.0.1:5000 -p SSH_PORT SSH_USER@SSH_HOST
```
