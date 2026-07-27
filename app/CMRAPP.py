# app/CMRAPP.py
import time

# Flask Web框架：用于构建Web应用
from flask import Flask, render_template, request, jsonify, send_file
# Flask跨域支持：允许浏览器从不同域名访问本服务
from flask_cors import CORS
# 操作系统接口模块：用于文件路径操作
import os
# 系统相关模块：用于修改Python路径
import sys
# JSON数据处理模块：用于API响应
import json
# Base64编码模块：用于图像数据编码
import base64
# 内存字节流处理模块：用于图像处理
from io import BytesIO
# Python图像处理库
from PIL import Image
# HTTP请求库：用于从URL下载图像
import requests
# 数值计算库：用于随机选择等操作
import numpy as np
# PyTorch深度学习框架（虽然这里主要用numpy，但导入以备后用）
import torch

# 固定路径基准，保证既能在项目根目录运行，也能 cd app 后运行。
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 从项目模块导入数据库类和配置类
from hash_database import HashDatabase, resolve_app_path  # 哈希数据库管理类
from config import Config                # 配置管理类


# 创建Flask应用实例，__name__表示当前模块名
app = Flask(__name__)
# 启用跨域资源共享（CORS），允许所有域名访问本API
CORS(app)  # 参数：Flask应用实例

config = Config(
    hash_model='MLP',
    dataset='mirflickr25k',  # 数据集名称
    hash_dim=16,  # 哈希维度
    db_type="hash",
)
# 创建数据库对象
db = HashDatabase(config=config)
# 加载模型权重
model_path = resolve_app_path(config.app_model_path)
db.load_trained_model(model_path)
# 加载已经生成好的数据库文件
db_file = resolve_app_path(config.db_file)
db.load_database(db_file)


# 主页路由：处理对网站根路径的GET请求
@app.route('/')
def index():
    """主页"""
    # 渲染HTML模板并返回给浏览器
    return render_template('index.html')  # 参数：模板文件名

# API接口：获取数据库信息
@app.route('/api/db/info', methods=['GET'])  # 装饰器：定义URL路径和允许的HTTP方法
def get_db_info():
    """获取数据库信息"""
    try:
        # 调用数据库的get_database_info方法获取信息
        info = db.get_database_info()
        # 返回成功信息（JSON格式）
        return jsonify(info)  # 参数：要转为JSON的Python字典
    except Exception as e:  # 捕获异常
        return jsonify({
            "status": "error",
            "message": str(e)  # 将异常转为字符串
        })


# API接口：执行搜索（支持图像和文本两种方式）
@app.route('/api/search', methods=['POST'])  # POST方法用于提交数据
def search():
    """执行搜索"""
    try:
        # 根据请求的内容类型决定处理方式【文件上传，浏览器会把请求体编码成 multipart/form-data】
        if request.content_type and 'multipart/form-data' in request.content_type:
            # 处理图像搜索（表单数据，通常用于文件上传）
            return handle_image_search(request)  # 参数：Flask请求对象
        else:
            # 处理文本搜索（JSON数据）
            return handle_text_search(request)   # 参数：Flask请求对象

    except Exception as e:  # 捕获所有异常
        return jsonify({"success": False,"error": str(e)})


# 处理图像搜索的内部函数
def handle_image_search(request, save_uploads=True, upload_dir=None):
    """
    处理图像搜索（文件上传或URL）

    参数:
        request: Flask 请求对象
        save_uploads: bool，是否保存上传图像
        upload_dir: str，保存路径（仅在 save_uploads=True 时生效）

    返回:
        JSON 响应
    """
    try:
        if upload_dir is None:
            upload_dir = os.path.join(APP_DIR, "uploads")
        # ---- 1. 获取请求参数 ----
        topk = int(request.form.get('topk', 5))  # 返回结果数量
        modality = request.form.get('modality', 'text')  # 搜索模态：'text' 或 'image'

        # ---- 2. 获取图像对象 ----
        image_file = request.files.get('image')  # 文件上传
        image_url = request.form.get('image_url')  # URL下载

        if image_file:
            # 从上传文件流创建 PIL Image
            image = Image.open(image_file.stream).convert("RGB")
        elif image_url:
            # 从 URL 下载图像
            response = requests.get(image_url)
            if response.status_code != 200:
                return jsonify({
                    "success": False,
                    "error": f"无法下载图像，HTTP状态码: {response.status_code}"
                })
            image = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            return jsonify({"success": False, "error": "未提供图像"})

        # ---- 3. 可选保存上传图像（监控/留存） ----
        if save_uploads:
            os.makedirs(upload_dir, exist_ok=True)  # 创建目录（如果不存在）
            if image_file:
                filename = f"{int(time.time())}_{image_file.filename.lower()}"  # 文件名加时间戳
            else:  # image_url
                filename = f"{int(time.time())}_download.jpg"
            save_path = os.path.join(upload_dir, filename)
            image.save(save_path)  # 保存图片

        # ---- 4. 计算图像哈希码 ----
        # 直接将 PIL Image 传给 compute_hash_from_image（不存成文件再传）
        query_hash = db.compute_hash_from_image(image)

        # ---- 5. 执行搜索 ----
        results = db.search(query_hash, topk=topk, modality=modality)

        # ---- 6. 返回 JSON 响应 ----
        return jsonify({
            "success": True,
            "search_type": "image-to-text" if modality == 'text' else "image-to-image",
            "query_hash": query_hash.tolist(),  # 返回查询哈希码（方便前端调试或缓存）
            "results": results
        })
    # 捕获所有异常，返回错误信息
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# 处理文本搜索的内部函数
def handle_text_search(request):
    """
    处理文本搜索（text-to-image 或 text-to-text）
    参数:
        request: Flask 请求对象
    返回:
        JSON 响应
    """
    try:
        # ---- 1. 解析请求参数 ----
        data = request.get_json()                          # 解析 JSON 请求
        text = data.get('text', '').strip()               # 文本内容，去除首尾空格
        topk = int(data.get('topk', 5))                  # 返回结果数量
        modality = data.get('modality', 'image')          # 搜索模态，默认 'image' (text-to-image)

        # ---- 2. 检查文本有效性 ----
        if not text:
            return jsonify({"success": False, "error": "文本不能为空"})

        # ---- 3. 计算文本哈希码 ----
        query_hash = db.compute_hash_from_text(text)       # 返回一维 numpy 数组

        # ---- 4. 执行搜索 ----
        results = db.search(query_hash, topk=topk, modality=modality)

        # ---- 5. 返回 JSON ----
        return jsonify({
            "success": True,
            "search_type": "text-to-image" if modality == 'image' else "text-to-text",
            "query_hash": query_hash.tolist(),            # 返回查询哈希码
            "results": results
        })

    except Exception as e:
        # 捕获异常并返回错误信息
        return jsonify({"success": False, "error": str(e)})




# API接口：使用已有的哈希码进行搜索（可用于前端缓存优化）
@app.route('/api/search/hash', methods=['POST'])
def search_by_hash():
    """使用现有的哈希码进行搜索（统一接口，前端缓存优化）"""

    try:
        data = request.get_json() or {}
        query_hash = data.get('hash')
        topk = int(data.get('topk', 5))
        modality = data.get('modality', 'text')  # 推荐统一从 JSON 获取

        if query_hash is None:
            return jsonify({"success": False, "error": "未提供哈希码"})

        # 确定查询类型
        query_type = 'image' if modality == 'text' else 'text'
        results = db.search(query_hash, topk=topk, modality=modality)
        search_type = f"{query_type}-to-{modality}"

        return jsonify({"success": True, "search_type": search_type, "results": results})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})



# API接口：获取图像详情（用于模态框显示）
@app.route('/api/image/<int:index>', methods=['GET'])  # <int:index>表示URL中的整数参数
def get_image_detail(index):
    """获取图像详情"""

    try:
        # 检查索引是否在有效范围内
        if index < 0 or index >= len(db.image_paths):  # db.image_paths是图像路径列表
            return jsonify({
                "success": False,
                "error": "索引超出范围"
            })

        image_path = db.image_paths[index]  # 根据索引获取图像路径

        # 读取图像并转换为base64编码（用于在网页中直接显示）
        if os.path.exists(image_path):      # 检查图像文件是否存在
            with open(image_path, 'rb') as f:  # 以二进制读取模式打开文件
                # 读取文件内容并转为base64字符串
                image_data = base64.b64encode(f.read()).decode('utf-8')

            # 获取该图像的哈希码和标签
            # 注意：db.image_hash_codes是二维数组，db.labels也是二维数组
            image_hash = db.image_hash_codes[index].tolist()  # 转为Python列表
            labels = db.labels[index].tolist() if db.labels is not None else []

            return jsonify({
                "success": True,
                "path": image_path,  # 原始图像路径
                "image_data": f"data:image/jpeg;base64,{image_data}",  # base64格式的图像数据
                "hash_code": image_hash,  # 该图像的哈希码
                "labels": labels         # 该图像的标签
            })
        else:  # 图像文件不存在
            return jsonify({"success": False,"error": "图像文件不存在"})

    except Exception as e:
        return jsonify({"success": False,"error": str(e)})



# Python主程序入口：当直接运行此文件时执行
if __name__ == '__main__':
    print("初始化跨模态检索系统...")
    # 获取并显示数据库信息
    info = db.get_database_info()
    print(info)
    print(f"数据集: {info.get('dataset')}")
    print(f"样本数: {info.get('num_samples')}")
    print(f"哈希维度: {info.get('hash_dim')} bits")

    print("🚀 启动Web应用...")
    print("访问 http://127.0.0.1:5000 使用系统")
    # 启动Flask Web服务器
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host='0.0.0.0', port=5000, debug=debug)
    # 参数：
    # host='0.0.0.0' - 监听所有网络接口，允许外部访问
    # port=5000 - 使用5000端口
    # 设置环境变量 FLASK_DEBUG=1 可启用调试模式。
