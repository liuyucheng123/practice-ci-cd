import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# 读取数据
df = pd.read_csv("training_data.csv")
X = df[["x"]]
y = df["y"]

# 训练线性回归模型
model = LinearRegression()
model.fit(X, y)

# 保存模型参数到文件
with open("linear_model.txt", "w", encoding="utf-8") as f:
    f.write(f"斜率(w): {model.coef_[0]}\n")
    f.write(f"截距(b): {model.intercept_}\n")

print("模型训练完成，已保存到 linear_model.txt")