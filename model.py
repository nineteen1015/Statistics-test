import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import seaborn as sns
from torch.cuda.amp import autocast, GradScaler
from functools import lru_cache

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 基础路径配置
BASE_PATH = r"D:\TOPTJ\pythonProject2"
DATA_PATH = os.path.join(BASE_PATH, "PKLot", "train")


# 环境增强函数
def 强光增强(image):
    gamma = 0.5
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)


def 下雨增强(image):
    output = np.copy(image)
    num_raindrops = 100
    for _ in range(num_raindrops):
        x1 = np.random.randint(0, image.shape[1])
        y1 = np.random.randint(0, image.shape[0])
        length = np.random.randint(5, 15)
        angle = np.random.uniform(-45, 45)
        x2 = x1 + int(length * np.cos(np.radians(angle)))
        y2 = y1 + int(length * np.sin(np.radians(angle)))
        cv2.line(output, (x1, y1), (x2, y2), (255, 255, 255), 1)
    return cv2.addWeighted(image, 0.7, output, 0.3, 0)


def 起雾增强(image):
    haze_intensity = 0.5
    image = image.astype(np.float32)
    fog = np.ones_like(image) * 255 * haze_intensity
    image = image * (1 - haze_intensity) + fog * haze_intensity
    return np.clip(image, 0, 255).astype(np.uint8)


def 传统方法分割(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)

    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    combined_mask = cv2.bitwise_or(mask_white, mask_yellow)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)
    return opened

class ParkingDataset(Dataset):
    @lru_cache(maxsize=1000)
    def __getitem__(self, idx):
        # 加载图像
        img_path = os.path.join(self.image_dir, self.image_files[idx])

        # 添加调试信息
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"图像文件不存在: {img_path}")

        try:
            image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法读取图像文件: {img_path}")
        except Exception as e:
            print(f"读取图像失败: {img_path}, 错误: {str(e)}")
            # 返回空白数据避免中断训练
            return torch.zeros((3, 256, 256)), torch.zeros((1, 256, 256))

        # 调整尺寸
        image = cv2.resize(image, (self.img_size, self.img_size))
    def __init__(self, image_dir, label_dir, img_size=256):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.img_size = img_size

        # 获取匹配的文件列表
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))])
        self.label_files = sorted([f for f in os.listdir(label_dir) if f.endswith('.txt')])

        # 验证文件对应关系
        self._validate_file_pairs()

    def _validate_file_pairs(self):
        # 检查文件数量匹配
        if len(self.image_files) != len(self.label_files):
            raise ValueError(f"图像和标注文件数量不匹配: {len(self.image_files)} vs {len(self.label_files)}")

        # 检查文件名对应
        for img_file, label_file in zip(self.image_files, self.label_files):
            img_base = os.path.splitext(img_file)[0]
            label_base = os.path.splitext(label_file)[0]
            if img_base != label_base:
                raise ValueError(f"文件不匹配: {img_file} vs {label_file}")

    def __len__(self):
        return len(self.image_files)

    def _parse_label(self, label_path):

        mask = np.zeros((self.img_size, self.img_size, 1), dtype=np.uint8)
        with open(label_path, 'r') as f:
            for line in f:
                # 解析YOLO格式: class x_center y_center width height
                class_id, x_center, y_center, width, height = map(float, line.strip().split())

                # 转换为像素坐标
                x_center *= self.img_size
                y_center *= self.img_size
                width *= self.img_size
                height *= self.img_size

                # 计算边界框坐标
                x1 = int(x_center - width / 2)
                y1 = int(y_center - height / 2)
                x2 = int(x_center + width / 2)
                y2 = int(y_center + height / 2)

                # 在mask上绘制矩形
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        return mask

    def __getitem__(self, idx):
        # 加载图像
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = cv2.imread(img_path)
        image = cv2.resize(image, (self.img_size, self.img_size))

        # 加载标注并生成mask
        label_path = os.path.join(self.label_dir, self.label_files[idx])
        mask = self._parse_label(label_path)

        # 数据增强
        if np.random.rand() > 0.5:
            # 随机选择增强方式
            aug = np.random.choice([强光增强, 下雨增强, 起雾增强])
            image = aug(image)

        # 转换为Tensor
        image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy(mask.transpose(2, 0, 1)).float() / 255.0

        return image, mask


# U-Net模型
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # 编码器 (修复通道数)
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  # 输出32通道
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),  # 输入改为32通道
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2)

        # 中间层 (调整通道数)
        self.middle = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),  # 输入64通道
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        # 解码器 (对应调整)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, 3, padding=1)  # 输入128→输出64
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),  # 64+64=128输入
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, 3, padding=1)  # 输入64→输出32
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),  # 32+32=64输入
            nn.ReLU(inplace=True)
        )

        self.final = nn.Conv2d(32, 1, 1)  # 输出层不需要激活函数

    def forward(self, x):
        # 编码器
        enc1 = self.enc1(x)  # [B,32,256,256]
        pool1 = self.pool1(enc1)  # [B,32,128,128]

        enc2 = self.enc2(pool1)  # [B,64,128,128]
        pool2 = self.pool2(enc2)  # [B,64,64,64]

        # 中间层
        mid = self.middle(pool2)  # [B,128,64,64]

        # 解码器
        up1 = self.up1(mid)  # [B,64,128,128]
        merge1 = torch.cat([enc2, up1], dim=1)  # [B,128,128,128]
        dec1 = self.dec1(merge1)  # [B,64,128,128]

        up2 = self.up2(dec1)  # [B,32,256,256]
        merge2 = torch.cat([enc1, up2], dim=1)  # [B,64,256,256]
        dec2 = self.dec2(merge2)  # [B,32,256,256]

        out = self.final(dec2)
        return out  # 直接输出logits
# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=20):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    # scaler = GradScaler()  # 新增梯度缩放器
    scaler = torch.cuda.amp.GradScaler()
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    # 添加进度条
    from tqdm import tqdm

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # 使用tqdm包装数据加载器
        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs}')

        for inputs, masks in pbar:
            inputs = inputs.to(device, non_blocking=True)  # 异步传输
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()

            # 混合精度前向传播
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, masks)

            # 缩放梯度并反向传播
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # 统计信息
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == masks).sum().item()
            total += masks.numel()

            # 更新进度条
            pbar.set_postfix({
                'loss': f"{running_loss / (pbar.n + 1):.4f}",
                'acc': f"{correct / total:.4f}"
            })

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total

        # 验证
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f'Epoch {epoch + 1}/{epochs}')
        print(f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}')
        print(f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}\n')

    return history


def evaluate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, masks in loader:
            inputs = inputs.to(device)
            masks = masks.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, masks)

            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == masks).sum().item()
            total += masks.numel()

    return running_loss / len(loader), correct / total


if __name__ == "__main__":
    # 新增GPU优化配置
    torch.backends.cudnn.benchmark = True  # 启用cuDNN自动优化器
    torch.backends.cudnn.enabled = True

    print(f"可用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f}GB")
    # 路径配置
    image_dir = os.path.join(DATA_PATH, "images")
    label_dir = os.path.join(DATA_PATH, "labels")

    print("=" * 50)
    print(f"图像目录: {image_dir}")
    print(f"标注目录: {label_dir}")
    print("=" * 50)

    # 验证路径存在
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"图像目录不存在: {image_dir}")
    if not os.path.exists(label_dir):
        raise FileNotFoundError(f"标注目录不存在: {label_dir}")

    try:
        full_dataset = ParkingDataset(image_dir, label_dir)
        print(f"成功加载 {len(full_dataset)} 个样本")
    except Exception as e:
        print(f"数据集加载失败: {str(e)}")
        exit()

    # 划分训练集和测试集
    train_idx, test_idx = train_test_split(
        range(len(full_dataset)),
        test_size=0.2,
        random_state=42
    )

    # 创建子集
    train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
    test_dataset = torch.utils.data.Subset(full_dataset, test_idx)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    # 初始化模型
    model = UNet()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 开始训练
    history = train_model(model, train_loader, test_loader, criterion, optimizer, epochs=20)

    # 保存模型
    torch.save(model.state_dict(), os.path.join(BASE_PATH, "parking_lot_model.pth"))
    print("模型已保存")

    # 定义测试环境增强
    环境增强方法 = {
        '原始数据': lambda x: x,
        '强光环境': 强光增强,
        '下雨环境': 下雨增强,
        '起雾环境': 起雾增强
    }

    环境准确率 = {}
    model.eval()

    with torch.no_grad():
        for env_name, augment in 环境增强方法.items():
            correct = 0
            total = 0

            for img, mask in test_dataset:
                # 应用环境增强
                img_np = img.numpy().transpose(1, 2, 0) * 255
                img_aug = augment(img_np.astype(np.uint8))

                # 转换回Tensor
                img_tensor = torch.from_numpy(img_aug.transpose(2, 0, 1)).float() / 255.0

                # 预测
                inputs = img_tensor.unsqueeze(0).to(device)
                masks = mask.unsqueeze(0).to(device)
                outputs = model(inputs)

                predicted = (outputs > 0.5).float()
                correct += (predicted == masks).sum().item()
                total += masks.numel()

            环境准确率[env_name] = correct / total


    traditional_acc = []
    for img, mask in test_dataset:
        image_np = img.numpy().transpose(1, 2, 0) * 255
        image_np = image_np.astype(np.uint8)
        traditional_mask = 传统方法分割(image_np)
        true_mask = mask.squeeze().numpy().astype(np.uint8) * 255

        traditional_mask = cv2.resize(traditional_mask, (256, 256))
        correct = (traditional_mask == true_mask).sum()
        total = true_mask.size
        traditional_acc.append(correct / total)

    环境准确率['传统方法'] = np.mean(traditional_acc)


    sample_idx = [0, 1, 2]
    plt.figure(figsize=(15, 10))

    for i, idx in enumerate(sample_idx):
        image_tensor, mask_tensor = test_dataset[idx]
        image_np = image_tensor.numpy().transpose(1, 2, 0) * 255
        image_np = image_np.astype(np.uint8)
        true_mask = mask_tensor.squeeze().numpy().astype(np.uint8) * 255

        # 传统方法
        traditional_mask = 传统方法分割(image_np)

        # U-Net预测
        with torch.no_grad():
            inputs = image_tensor.unsqueeze(0).to(device)
            outputs = model(inputs)
            pred_mask = (outputs.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255


        plt.subplot(3, 4, i * 4 + 1)
        plt.imshow(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
        plt.title('输入图像')
        plt.axis('off')

        plt.subplot(3, 4, i * 4 + 2)
        plt.imshow(true_mask, cmap='gray')
        plt.title('真实标注')
        plt.axis('off')

        plt.subplot(3, 4, i * 4 + 3)
        plt.imshow(traditional_mask, cmap='gray')
        plt.title('传统方法')
        plt.axis('off')

        plt.subplot(3, 4, i * 4 + 4)
        plt.imshow(pred_mask, cmap='gray')
        plt.title('U-Net预测')
        plt.axis('off')

    plt.savefig('方法对比示例.png', dpi=300, bbox_inches='tight')

    # 可视化
    # 环境准确率对比图
    plt.figure(figsize=(10, 6))
    plt.bar(环境准确率.keys(), 环境准确率.values(), color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    plt.title('不同环境下的模型准确率对比')
    plt.ylabel('准确率')
    plt.ylim(0.7, 1.0)
    plt.savefig('环境准确率对比.png', dpi=300, bbox_inches='tight')

    # 训练过程可视化
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='训练准确率')
    plt.plot(history['val_acc'], label='验证准确率')
    plt.title('训练准确率曲线')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.title('训练损失曲线')
    plt.legend()
    plt.savefig('训练过程.png', dpi=300, bbox_inches='tight')

    # 预测示例
    sample_idx = [0, 1, 2]
    plt.figure(figsize=(15, 10))

    # 获取设备信息
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for i, idx in enumerate(sample_idx):
        image, mask = test_dataset[idx]
        with torch.no_grad():
            # 添加设备转换
            pred = model(image.unsqueeze(0).to(device)).cpu().squeeze()

        plt.subplot(3, 3, i * 3 + 1)
        plt.imshow(image.numpy().transpose(1, 2, 0))
        plt.title('输入图像')
        plt.axis('off')

        plt.subplot(3, 3, i * 3 + 2)
        plt.imshow(mask.squeeze().numpy(), cmap='gray')
        plt.title('真实标注')
        plt.axis('off')

        plt.subplot(3, 3, i * 3 + 3)
        plt.imshow(pred.squeeze().numpy() > 0.5, cmap='gray')
        plt.title('预测结果')
        plt.axis('off')

    plt.savefig('预测示例.png', dpi=300, bbox_inches='tight')

    # +++ 新增准确率对比图（在原有可视化之后）+++
    plt.figure(figsize=(12, 6))
    methods = list(环境准确率.keys())
    values = list(环境准确率.values())

    colors = plt.cm.rainbow(np.linspace(0, 1, len(methods)))
    plt.bar(methods, values, color=colors)
    plt.title('不同方法的准确率对比')
    plt.ylabel('准确率')
    plt.ylim(0.4, 1.0)
    plt.grid(axis='y', linestyle='--')

    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.3f}", ha='center')

    plt.savefig('方法准确率对比.png', dpi=300, bbox_inches='tight')