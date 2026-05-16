import atexit
#atexit 是 Python 标准库里的一个模块，用于注册程序退出时需要执行的函数。
# 简单来说：当 Python 解释器正常终止时，注册的函数会被自动调用。

def goodbye():
    print("程序退出啦~")

# 注册函数
atexit.register(goodbye)

print("程序运行中...")
