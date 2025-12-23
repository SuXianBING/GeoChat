import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split

# 1. 增强版探测器：加深了一点点，并加入 BatchNorm 稳定分布
class IntentProbe(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=512, output_dim=4):
        super(IntentProbe, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
    
    def forward(self, x):
        return self.net(x)

# 2. 加载数据
X = torch.from_numpy(np.load("x_text_features.npy")).float()
y = torch.from_numpy(np.load("y_intent_labels.npy")).long()

dataset = TensorDataset(X, y)
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

# 30万数据建议 Batch Size 大一点，提高 BatchNorm 的稳定性
train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=2048)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = IntentProbe().to(device)

# 3. 【核心改进】注入类别权重
# 权重越高，模型预测错这一类时的“惩罚”就越大
weights = torch.tensor([0.1913, 0.6687, 1.2818, 1.8581], dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

# 使用 AdamW 优化器，带权重衰减防止过拟合
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
# 余弦退火调度器：让学习率平滑下降
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

# 4. 训练
print("开始平衡类别训练...")
for epoch in range(20):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    scheduler.step()
    
    # 验证
    model.eval()
    correct = 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            pred = model(bx).argmax(dim=1)
            correct += (pred == by).sum().item()
    
    acc = 100 * correct / val_size
    print(f"Epoch {epoch+1:02d} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {acc:.2f}%")

torch.save(model.state_dict(), "intent_probe_weights_balanced.pth")
print("训练完成，权重已保存为 intent_probe_weights_balanced.pth")