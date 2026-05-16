import logging

# ---------------------------
# 1. 基本配置
# ---------------------------
logging.basicConfig(
    level=logging.INFO,                 # 输出 INFO 以上的日志
    format='%(asctime)s | %(levelname)s | %(message)s',  # 日志格式
    datefmt='%Y-%m-%d %H:%M:%S',       # 时间格式
    handlers=[
        logging.StreamHandler(),        # 控制台输出
        logging.FileHandler("logs", mode='a', encoding='utf-8')  # 追加日志文件
    ]
)

# ---------------------------
# 2. 使用示例
# ---------------------------
logging.info("训练开始")
logging.debug("这条只会写入文件，不显示在控制台")  # 因为 level 是 INFO
logging.warning("出现警告")
logging.error("出现错误")
