import torch
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
from model import FusionResNet3D
from dataset import HSIRGBDataset

# 从外部目录加载数据
dataset = HSIRGBDataset('../data', target_size=(64,64))
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_ds, test_ds = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_ds, batch_size=5, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=5, shuffle=False)

# 初始化模型
model = FusionResNet3D()
criterion = torch.nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

Epoch = 20
# 训练
for epoch in range(Epoch):
    model.train()
    total_loss = 0
    for hsi, rgb, y in train_loader:
        optimizer.zero_grad()
        pred = model(hsi, rgb)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/20] Loss: {total_loss/len(train_loader):.6f}")

# 评估
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for hsi, rgb, y in test_loader:
        p = model(hsi, rgb)
        y_true.extend(y.numpy())
        y_pred.extend(p.numpy())

r2 = r2_score(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
print(f"R²={r2:.4f}, RMSE={rmse:.4f}")
