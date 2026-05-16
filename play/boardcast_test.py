import numpy as np

# 原始数组
A = np.array([[1, 0],
              [0, 1]])  # shape: (2, 2)

B = np.array([[1, 1],
              [1, 0],
              [0, 1]])  # shape: (3, 2)

# 手动添加None维度
A_expanded = A[:, None, :]  # shape: (2, 1, 2)
B_expanded = B[None, :, :]  # shape: (1, 3, 2)

print(f"A.shape = {A.shape} → A[:, None, :].shape = {A_expanded.shape}")
print(f"B.shape = {B.shape} → B[None, :, :].shape = {B_expanded.shape}")
print(A_expanded)
print(B_expanded)

# 现在可以广播了！
result = A_expanded + B_expanded  # shape: (2, 3, 2)
print(f"广播结果 shape = {result.shape}")
print(f"广播结果:\n{result}")