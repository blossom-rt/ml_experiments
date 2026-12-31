import os
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 锚定到脚本所在目录，确保路径不依赖工作目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(_SCRIPT_DIR)

SEED = 42
VAL_SIZE = 6000
EPOCHS = 10
BATCH_SIZE = 64
LR = 0.001


def set_seed(seed=SEED):
    """固定 Python / NumPy / PyTorch 随机种子以保证结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 数据预处理与增强
# 训练集：归一化 + 数据增强
train_transform = transforms.Compose([
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 验证集与测试集：仅归一化（不做增强）
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

torchvision.datasets.MNIST.resources = [
    ("https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz", None),
    ("https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz", None),
    ("https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz", None),
    ("https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz", None),
]


def load_data(val_size=VAL_SIZE, seed=SEED):
    """加载 MNIST 数据集：从官方 60,000 训练样本中划分 train/val，官方 10,000 测试集保持完全盲测"""
    train_full_aug = datasets.MNIST(
        root='./data', train=True, download=True, transform=train_transform
    )
    train_full_eval = datasets.MNIST(
        root='./data', train=True, download=True, transform=eval_transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=eval_transform
    )

    n_total = len(train_full_aug)
    n_train = n_total - val_size
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    train_indices = perm[:n_train]
    val_indices = perm[n_train:]

    train_subset = Subset(train_full_aug, train_indices)
    val_subset = Subset(train_full_eval, val_indices)

    loader_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(val_subset, batch_size=1000, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    return train_loader, val_loader, test_loader


class ImprovedCNN(nn.Module):
    """改进的CNN模型：添加BatchNorm + Dropout + 更深的卷积层"""
    def __init__(self, dropout_rate=0.5):
        super(ImprovedCNN, self).__init__()
        # 卷积块1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        # 卷积块2
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.dropout_fc = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, 10)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 卷积块1
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        # 卷积块2
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # 全连接
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.bn_fc(self.fc1(x)))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        return x


def train(model, device, train_loader, criterion, optimizer, epoch, writer=None):
    model.train()
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 100 == 0:
            print(f"Train Epoch: {epoch+1} [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}")
            if writer is not None:
                writer.add_scalar('Train/Loss_step', loss.item(), epoch * len(train_loader) + batch_idx)

    avg_train_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1} 平均训练损失: {avg_train_loss:.4f}")
    if writer is not None:
        writer.add_scalar('Train/Loss_epoch', avg_train_loss, epoch)
    return avg_train_loss


def evaluate(model, device, loader, criterion):
    """在指定数据集上计算平均交叉熵损失、正确样本数与准确率"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = len(loader.dataset)
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, correct, total, accuracy


def plot_training_curves(history, test_loss, test_acc, save_path="./docs/training_curves.png"):
    """绘制训练/验证损失曲线与验证集准确率曲线，并标注最终盲测结果"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    val_accs = [h["val_acc"] for h in history]
    lrs = [h["lr"] for h in history]

    best_idx = max(range(len(history)), key=lambda i: (history[i]["val_acc"], -history[i]["val_loss"]))
    best_ep = epochs[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    # 左图：损失曲线
    ax1.plot(epochs, train_losses, 'o-', color='#4C72B0', linewidth=2, markersize=5, label='Train Loss')
    ax1.plot(epochs, val_losses, 's-', color='#DD8452', linewidth=2, markersize=5, label='Val Loss (6k)')
    ax1.axhline(test_loss, color='#55A868', linestyle='--', linewidth=1.4, label=f'Blind Test Loss ({test_loss:.4f})')
    ax1.set_title('Cross-Entropy Loss (Train / Val / Blind Test)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_xticks(epochs)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc='upper right')

    # 右图：验证准确率曲线
    ax2.plot(epochs, val_accs, 's-', color='#4C72B0', linewidth=2, markersize=5, label='Val Accuracy (6k)')
    ax2.scatter([best_ep], [val_accs[best_idx]], color='#C44E52', s=70, zorder=5,
                label=f'Selected Checkpoint (Ep {best_ep}: {val_accs[best_idx]:.2f}%)')
    ax2.axhline(test_acc, color='#55A868', linestyle='--', linewidth=1.4,
                label=f'Blind Test Accuracy ({test_acc:.2f}%)')

    # 标注学习率衰减轮次
    for i in range(1, len(lrs)):
        if lrs[i] < lrs[i - 1]:
            ax2.axvline(epochs[i], color='#888888', linestyle=':', linewidth=1.2)
            ax2.text(epochs[i] + 0.08, min(val_accs) + 0.05, f'LR→{lrs[i]:.0e}', fontsize=7.5, color='#555555')

    ax2.set_title('Validation Accuracy & Final Blind Test Score', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_xticks(epochs)
    y_low = max(95.0, min(val_accs) - 0.5)
    ax2.set_ylim(y_low, 100.05)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc='lower right')

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"训练曲线已保存到 {save_path}")


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"显卡型号: {torch.cuda.get_device_name(0)}")
    print(f"随机种子: {SEED} | 划分: 54,000 训练 / {VAL_SIZE:,} 验证 / 10,000 盲测")

    train_loader, val_loader, test_loader = load_data(val_size=VAL_SIZE, seed=SEED)

    model = ImprovedCNN(dropout_rate=0.5).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    writer = SummaryWriter(log_dir='./runs/mnist_cnn_improved')

    example_data, _ = next(iter(train_loader))
    writer.add_graph(model, example_data.to(device))

    best_val_acc = -1.0
    best_val_loss = float('inf')
    best_epoch = 0
    history = []

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        train_loss = train(model, device, train_loader, criterion, optimizer, epoch, writer)
        val_loss, val_correct, val_total, val_acc = evaluate(model, device, val_loader, criterion)
        print(f"验证集: 平均损失: {val_loss:.4f}, 准确率: {val_correct}/{val_total} ({val_acc:.2f}%)")

        writer.add_scalar('Val/Loss', val_loss, epoch)
        writer.add_scalar('Val/Accuracy', val_acc, epoch)

        # 学习率调度与最佳模型选择严格仅依据验证集，官方测试集全程隔离
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Train/LearningRate', current_lr, epoch)
        print(f"当前学习率: {current_lr:.6f}")

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), './best_mnist_cnn.pth')
            print(f"最佳模型已保存（基于验证集）！Epoch {best_epoch}, Val Acc: {best_val_acc:.2f}%, Val Loss: {best_val_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 4),
            "lr": current_lr,
        })

    # 训练与模型选择彻底结束后，重新加载验证集选出的最佳权重，在官方测试集上仅盲测一次
    model.load_state_dict(torch.load('./best_mnist_cnn.pth', map_location=device, weights_only=True))
    test_loss, test_correct, test_total, test_acc = evaluate(model, device, test_loader, criterion)
    writer.add_scalar('Test/Loss_final', test_loss, best_epoch - 1)
    writer.add_scalar('Test/Accuracy_final', test_acc, best_epoch - 1)
    writer.close()

    print("\n训练完成！")
    print(f"最佳验证轮次: Epoch {best_epoch} | Val Acc: {best_val_acc:.2f}% | Val Loss: {best_val_loss:.4f}")
    print(f"官方测试集盲测结果: {test_correct}/{test_total} ({test_acc:.2f}%) | Test Loss: {test_loss:.4f}")
    print("日志已保存到 ./runs/mnist_cnn_improved")
    print("最佳模型已保存到 ./best_mnist_cnn.pth")

    os.makedirs('./docs', exist_ok=True)
    summary = {
        "seed": SEED,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "test_size": test_total,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 6),
        "test_correct": test_correct,
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 6),
        "history": history,
    }
    with open('./docs/training_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_training_curves(history, test_loss, test_acc, "./docs/training_curves.png")


if __name__ == "__main__":
    main()
