import os
import pickle
import torch
torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False  # 可选，保险起见也关掉
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch.nn import CrossEntropyLoss
from torch import nn
# import sinabs.exodus.layers as sel
import sinabs.layers as sl
import sinabs
from sinabs.activation import MultiSpike
from sinabs.activation.surrogate_gradient_fn import PeriodicExponential
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
class CustomEventDataset(Dataset):
    def __init__(self, path, num_target_bins=30):
        super(CustomEventDataset, self).__init__()
        self.path = path
        self.num_time_bins = 30
        self.num_target_bins = num_target_bins
        self.samples = [
            os.path.join(self.path, file) for file in os.listdir(self.path)
            if os.path.isfile(os.path.join(self.path, file)) and file.endswith(".pkl")
            # and "s1.2" not in file
            # and "s1.4" not in file
            # and "s1.6" not in file
            and "s1.8" not in file
            and "s2.0" not in file
        ]
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        file_path = self.samples[idx]
        with open(file_path, "rb") as f:
            spike_tensor = pickle.load(f)
        if not isinstance(spike_tensor, torch.Tensor):
            spike_tensor = torch.tensor(spike_tensor, dtype=torch.float32)  # ✅ 转换 NumPy 数组为 PyTorch Tensor
        if spike_tensor.shape != (1, 20, 20, 30):
            raise ValueError(f"❌ 文件 {file_path} 数据形状异常: {spike_tensor.shape}, 期望 (1, 50, 50, 30)")
        # 变形数据: 将时间维度放到前面，变为 (30, 1, 50, 50)
        spike_tensor = spike_tensor.permute(3, 0, 1, 2).reshape(-1, 1, 20, 20)
        # spike_tensor = spike_tensor.reshape(30, -1)
        # 设定标签
        if "nonslip" in file_path:
            label = 0
        elif "incipientslip" in file_path:
            label = 1
        elif "grossslip" in file_path:
            label = 2
        else:
            raise ValueError(f"⚠️ 文件 {file_path} 无法识别类别，必须包含 'nonslip'、'incipientslip' 或 'grossslip'")
        return spike_tensor, torch.tensor(label, dtype=torch.float32)  # ✅ BCEWithLogitsLoss 需要 float 类型

device = "cuda:0" if torch.cuda.is_available() else "cpu"
test_path = "E:/incipient_dataset/nwtest_20"
batch_size = 64
n_time_steps = 30

test_dataset = CustomEventDataset(test_path, num_target_bins=30)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size,
                                num_workers=0, drop_last=False, shuffle=False)
snn_bptt = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1),
    nn.BatchNorm2d(16),
    sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=64,
                min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
    nn.Conv2d(16, 32, 3, padding=1, stride=2),
    nn.BatchNorm2d(32),
    sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=64,
                min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
    nn.Flatten(),
    nn.Linear(32 * 10 * 10, 128),
    sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=64,
                min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
    nn.Linear(128, 3),
    sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=64,
                min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
).to(device)

save_path = "E:/incipient_dataset/test_code/sel_modele44.pth"
print(f"🔹 Loading model weights from {save_path}...")
checkpoint = torch.load(save_path, map_location=device)
checkpoint = {k: v for k, v in checkpoint.items() if "v_mem" not in k}
snn_bptt.load_state_dict(checkpoint, strict=False)
snn_bptt.eval()
print("✅ Model loaded successfully!")

criterion = CrossEntropyLoss()
test_loss = 0.0
test_correct_predictions = []
all_preds = []
all_labels = []

with torch.no_grad():
    test_p_bar = tqdm(test_dataloader)
    for data, label in test_p_bar:
        # reshape the input from [Batch, Time, Channel, Height, Width] into [Batch*Time, Channel, Height, Width]
        sinabs.reset_states(snn_bptt)
        data = data.reshape(-1, 1, 20, 20).to(dtype=torch.float, device=device)
        label = label.to(dtype=torch.long, device=device)
        # forward
        output = snn_bptt(data)
        # reshape the output from [Batch*Time, num_classes] into [Batch, Time, num_classes]
        output = output.reshape(batch_size, n_time_steps, -1)
        # accumulate all time-steps output for final prediction
        output = output.sum(dim=1)
        # calculate accuracy
        test_loss += criterion(output, label).item()
        pred = output.argmax(dim=1, keepdim=True)
        test_correct_predictions.append(pred.eq(label.view_as(pred)))
        all_preds.extend(pred.squeeze().cpu().numpy())
        all_labels.extend(label.cpu().numpy())

test_loss /= len(test_dataloader)
test_correct_predictions = torch.cat(test_correct_predictions)
test_accuracy = test_correct_predictions.sum().item() / len(test_correct_predictions) * 100
print(f"🔹 Testing Loss: {test_loss:.4f} | Testing Accuracy: {test_accuracy:.2f}%\n")

# 混淆矩阵可视化
cm = confusion_matrix(all_labels, all_preds)
class_names = ["No slip", "Incipient slip", "Gross slip"]
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            annot_kws={"size": 16})  # ✅ 设置热力图内文字大小
#plt.title("Confusion Matrix", fontsize=16)  # ✅ 标题字体
plt.xlabel("Estimated Label", fontsize=16)  # ✅ x轴标题字体
plt.ylabel("True Label", fontsize=16)       # ✅ y轴标题字体
plt.xticks(fontsize=15)  # ✅ x轴刻度字体
plt.yticks(fontsize=15)  # ✅ y轴刻度字体
plt.tight_layout()
plt.show()