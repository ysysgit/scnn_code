import torch
from torch import nn

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False


#######################################################################################################
# 1. LSTM-CNN 模型（和你训练时用的一致）
#######################################################################################################
class LSTMCNN(nn.Module):
    def __init__(self, num_classes=3, hidden_size=128, num_layers=1):
        super(LSTMCNN, self).__init__()

        # CNN 特征提取部分：结构尽量对齐你原来的 CNN
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, 3, padding=1, stride=2),  # 输出 (32,10,10)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Flatten(),  # -> 32*10*10
            nn.Linear(32 * 10 * 10, 128),
            nn.ReLU(inplace=True),
        )
        feature_dim = 128

        # LSTM：输入尺寸 = feature_dim
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # 输入 (B, T, F)
            bidirectional=False,
        )

        # 最终分类层
        self.fc_out = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        x: (B, T, 1, 20, 20)
        """
        B, T, C, H, W = x.shape

        # 合并 B 和 T，逐帧提 CNN 特征
        x = x.reshape(B * T, C, H, W)              # (B*T, 1, 20, 20)
        feat = self.feature_extractor(x)           # (B*T, 128)

        # 还原成 (B, T, 128)，送入 LSTM
        feat = feat.reshape(B, T, -1)              # (B, T, 128)
        lstm_out, (h_n, c_n) = self.lstm(feat)     # lstm_out: (B, T, H)

        # 取最后一个时间步的 hidden state：lstm_out[:, -1, :]
        last_hidden = lstm_out[:, -1, :]           # (B, hidden_size)

        out = self.fc_out(last_hidden)             # (B, num_classes)
        return out


#######################################################################################################
# 2. 基础工具：参数量 & MAC 计算
#######################################################################################################
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def conv2d_macs(conv, h_in, w_in):
    """
    和你之前 CNN FLOPs 计算一样：
    MACs = k_h * k_w * C_in * C_out * H_out * W_out
    """
    in_c = conv.in_channels
    out_c = conv.out_channels
    k_h, k_w = conv.kernel_size
    s_h, s_w = conv.stride
    p_h, p_w = conv.padding

    h_out = (h_in + 2 * p_h - k_h) // s_h + 1
    w_out = (w_in + 2 * p_w - k_w) // s_w + 1

    macs = k_h * k_w * in_c * out_c * h_out * w_out
    return macs, h_out, w_out


def linear_macs(fc):
    """
    全连接层 MACs = in_features * out_features
    """
    return fc.in_features * fc.out_features


#######################################################################################################
# 3. CNN feature_extractor 的 MAC 统计（单个时间步）
#######################################################################################################
def estimate_feature_extractor_macs(feature_extractor, h_in=20, w_in=20):
    """
    只统计 feature_extractor 里的 Conv / Linear 的 MAC 数（单帧输入）。
    不统计 BN / ReLU / Flatten。
    """
    h, w = h_in, w_in
    total_macs = 0

    for m in feature_extractor.modules():
        if isinstance(m, nn.Conv2d):
            macs, h, w = conv2d_macs(m, h, w)
            total_macs += macs
        elif isinstance(m, nn.Linear):
            total_macs += linear_macs(m)
        else:
            # BN / ReLU / Flatten 等不计入 MAC
            pass

    return total_macs  # 单帧 (1,20,20) 通过 feature_extractor 的 MAC 数


#######################################################################################################
# 4. LSTM 部分的 MAC 统计
#######################################################################################################
def estimate_lstm_macs(lstm: nn.LSTM, seq_len: int, batch_size: int = 1):
    """
    严格基于 PyTorch LSTM 的权重矩阵大小来统计 MAC 数：
      - 对每一层、每个方向：
        MACs_per_timestep = weight_ih.numel() + weight_hh.numel()
      - 对整个序列：* seq_len * batch_size
    不考虑 bias 的加法（通常很小，可以忽略）。
    """
    total_macs = 0
    num_layers = lstm.num_layers
    num_directions = 2 if lstm.bidirectional else 1

    for layer in range(num_layers):
        for direction in range(num_directions):
            suffix = '_reverse' if direction == 1 else ''
            weight_ih = getattr(lstm, f'weight_ih_l{layer}{suffix}')
            weight_hh = getattr(lstm, f'weight_hh_l{layer}{suffix}')

            macs_per_t = weight_ih.numel() + weight_hh.numel()
            total_macs += macs_per_t * seq_len * batch_size

    return total_macs


#######################################################################################################
# 5. 整个 LSTMCNN 的 MAC / FLOPs 统计（单个序列）
#######################################################################################################
def estimate_lstmcnn_macs(model: LSTMCNN, seq_len=30, in_h=20, in_w=20, batch_size=1):
    """
    统计单个序列 (T=seq_len, 1, in_h, in_w) 输入时：
      - CNN feature_extractor 在 T 个时间步上的 MAC 总数
      - LSTM 在 T 个时间步上的 MAC 总数
      - 最终 fc_out 的 MAC 数
    并给出总 MAC 和对应 FLOPs（2 * MAC）。
    """
    # CNN 特征提取（单帧）
    macs_feat_per_t = estimate_feature_extractor_macs(model.feature_extractor, in_h, in_w)
    macs_feat_total = macs_feat_per_t * seq_len * batch_size

    # LSTM
    macs_lstm_total = estimate_lstm_macs(model.lstm, seq_len=seq_len, batch_size=batch_size)

    # 最终分类全连接层
    macs_fc_out = linear_macs(model.fc_out) * batch_size

    # 总 MAC
    total_macs = macs_feat_total + macs_lstm_total + macs_fc_out

    # 按你之前 CNN 的风格：FLOPs = 2 * MAC（乘加）
    total_flops = 2 * total_macs

    stats = {
        "macs_feat_per_t": macs_feat_per_t,
        "macs_feat_total": macs_feat_total,
        "macs_lstm_total": macs_lstm_total,
        "macs_fc_out": macs_fc_out,
        "total_macs": total_macs,
        "total_flops": total_flops,
    }
    return stats


#######################################################################################################
# 6. 主程序：打印 LSTMCNN 的 MAC / FLOPs（单序列）
#######################################################################################################
if __name__ == "__main__":
    seq_len = 30       # 时间步数 T
    in_h, in_w = 20, 20
    num_classes = 3
    hidden_size = 128
    num_layers = 1
    batch_size = 1     # 这里按单个样本（单个序列）统计

    model = LSTMCNN(
        num_classes=num_classes,
        hidden_size=hidden_size,
        num_layers=num_layers
    )

    print("📦 LSTMCNN 参数量：", count_parameters(model))

    stats = estimate_lstmcnn_macs(
        model,
        seq_len=seq_len,
        in_h=in_h,
        in_w=in_w,
        batch_size=batch_size,
    )

    print("\n🧮 MAC 统计（单个序列，形状 T×1×20×20，T = {}）：".format(seq_len))
    print(f"  CNN feature_extractor MACs per timestep : {stats['macs_feat_per_t']:,d}")
    print(f"  CNN feature_extractor MACs per sequence : {stats['macs_feat_total']:,d}")
    print(f"  LSTM MACs per sequence                  : {stats['macs_lstm_total']:,d}")
    print(f"  FC out MACs per sequence                : {stats['macs_fc_out']:,d}")
    print(f"  -----------------------------------------------")
    print(f"  Total MACs per sequence                 : {stats['total_macs']:,d}")
    print(f"  Total FLOPs per sequence (≈2*MACs)      : {stats['total_flops']:,d}")
    print(f"  ≈ {stats['total_flops']/1e6:.3f} MFLOPs / sequence")







import os
import pickle
import torch
from torch import nn
from torch.utils.data import Dataset
from tqdm import tqdm

import sinabs
import sinabs.layers as sl
from sinabs.activation import MultiSpike
from sinabs.activation.surrogate_gradient_fn import PeriodicExponential

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False

########################################
# 1. 数据集：SCNN 用 (T,1,20,20)
########################################
class CustomEventDataset(Dataset):
    def __init__(self, path, num_time_bins=30):
        super(CustomEventDataset, self).__init__()
        self.path = path
        self.num_time_bins = num_time_bins

        self.samples = [
            os.path.join(self.path, file)
            for file in os.listdir(self.path)
            if os.path.isfile(os.path.join(self.path, file))
            and file.endswith(".pkl")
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
            spike_tensor = torch.tensor(spike_tensor, dtype=torch.float32)

        if spike_tensor.shape != (1, 20, 20, 30):
            raise ValueError(
                f"❌ 文件 {file_path} 数据形状异常: {spike_tensor.shape}, 期望 (1, 20, 20, 30)"
            )

        # 变成 (T,1,20,20)，与 SCNN 训练时一致
        x = spike_tensor.permute(3, 0, 1, 2).reshape(-1, 1, 20, 20)

        if "nonslip" in file_path:
            label = 0
        elif "incipientslip" in file_path:
            label = 1
        elif "grossslip" in file_path:
            label = 2
        else:
            raise ValueError(
                f"⚠️ 文件 {file_path} 无法识别类别，必须包含 'nonslip'、'incipientslip' 或 'grossslip'"
            )

        return x, torch.tensor(label, dtype=torch.long)


########################################
# 2. SCNN 结构
########################################
def build_scnn(batch_size=1, num_classes=3):
    # batch_size=1 用于逐样本统计
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),   # Conv1
        nn.BatchNorm2d(16),
        sl.IAFSqueeze(
            spike_threshold=2.0,
            spike_fn=MultiSpike,
            batch_size=batch_size,
            min_v_mem=-1.0,
            surrogate_grad_fn=PeriodicExponential()
        ),  # IAF1

        nn.Conv2d(16, 32, 3, padding=1, stride=2),  # Conv2
        nn.BatchNorm2d(32),
        sl.IAFSqueeze(
            spike_threshold=2.0,
            spike_fn=MultiSpike,
            batch_size=batch_size,
            min_v_mem=-1.0,
            surrogate_grad_fn=PeriodicExponential()
        ),  # IAF2

        nn.Flatten(),
        nn.Linear(32 * 10 * 10, 128),  # FC1
        sl.IAFSqueeze(
            spike_threshold=2.0,
            spike_fn=MultiSpike,
            batch_size=batch_size,
            min_v_mem=-1.0,
            surrogate_grad_fn=PeriodicExponential()
        ),  # IAF3

        nn.Linear(128, num_classes),   # FC2
        sl.IAFSqueeze(
            spike_threshold=2.0,
            spike_fn=MultiSpike,
            batch_size=batch_size,
            min_v_mem=-1.0,
            surrogate_grad_fn=PeriodicExponential()
        ),  # IAF4（输出层，可选是否统计）
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


########################################
# 3. conv2d 的输出尺寸工具（用于形状推导）
########################################
def conv2d_out_hw(conv, h_in, w_in):
    k_h, k_w = conv.kernel_size
    s_h, s_w = conv.stride
    p_h, p_w = conv.padding
    h_out = (h_in + 2 * p_h - k_h) // s_h + 1
    w_out = (w_in + 2 * p_w - k_w) // s_w + 1
    return h_out, w_out


########################################
# 4. 形状推导 + IAF fan-out（Sorbaro 风格）
########################################
def compute_module_shapes(model, in_c=1, in_h=20, in_w=20):
    """
    只用结构信息（不跑前向）推导每个 module “进入该 module 之前”的特征图形状：
      - 对 conv / BN / IAF：保存 (C, H, W)
      - 对 Flatten / Linear：保存向量维度 F
    返回 dict: idx -> {"is_flat": bool, "C":..., "H":..., "W":..., "F":...}
    """
    modules = list(model.modules())
    shapes = {}

    C, H, W = in_c, in_h, in_w
    is_flat = False
    F = None

    for i, m in enumerate(modules):
        shapes[i] = {
            "is_flat": is_flat,
            "C": C,
            "H": H,
            "W": W,
            "F": F,
        }

        if isinstance(m, nn.Conv2d):
            H, W = conv2d_out_hw(m, H, W)
            C = m.out_channels
            is_flat = False
            F = None
        elif isinstance(m, (nn.BatchNorm2d, sl.IAFSqueeze)):
            # 形状不变
            pass
        elif isinstance(m, nn.Flatten):
            if C is None or H is None or W is None:
                raise RuntimeError("Flatten 前缺少有效 (C,H,W)")
            F = C * H * W
            C = H = W = None
            is_flat = True
        elif isinstance(m, nn.Linear):
            F = m.out_features
            C = H = W = None
            is_flat = True
        else:
            pass

    return shapes


def compute_iaf_fanouts_sorbaro(model, in_c=1, in_h=20, in_w=20):
    """
    对每个 IAF 层计算 fan-out：
      f_out^l = N_syn(total) / N_neurons^l
    其中 N_syn(total) 是该 IAF 层到下一个 Conv/Linear 的总突触数，
    N_neurons^l 是该 IAF 层神经元数量（每个时间步）。
    """
    modules = list(model.modules())
    shapes = compute_module_shapes(model, in_c=in_c, in_h=in_h, in_w=in_w)

    iaf_infos = []   # (name, fanout)

    for i, m in enumerate(modules):
        if not isinstance(m, sl.IAFSqueeze):
            continue

        shape_i = shapes[i]
        # 该 IAF 层的神经元数
        if shape_i["is_flat"]:
            if shape_i["F"] is None:
                raise RuntimeError(f"IAF at idx {i} 缺少 F")
            neurons_l = shape_i["F"]
        else:
            if (shape_i["C"] is None or
                shape_i["H"] is None or
                shape_i["W"] is None):
                raise RuntimeError(f"IAF at idx {i} 缺少 (C,H,W)")
            neurons_l = shape_i["C"] * shape_i["H"] * shape_i["W"]

        # 向后找到最近的 Conv/Linear，作为“下一层组”
        total_synapses = 0
        for j in range(i + 1, len(modules)):
            mj = modules[j]
            shape_j = shapes[j]

            if isinstance(mj, nn.Conv2d):
                # conv 的输入形状（进入 conv 之前）
                C_in = shape_j["C"]
                H_in = shape_j["H"]
                W_in = shape_j["W"]
                if C_in is None or H_in is None or W_in is None:
                    raise RuntimeError(f"Conv2d at idx {j} 缺少 (C_in,H_in,W_in)")

                k_h, k_w = mj.kernel_size
                s_h, s_w = mj.stride
                p_h, p_w = mj.padding

                H_out = (H_in + 2 * p_h - k_h) // s_h + 1
                W_out = (W_in + 2 * p_w - k_w) // s_w + 1

                fan_in_per_out = C_in * k_h * k_w
                N_out = mj.out_channels * H_out * W_out
                total_synapses = fan_in_per_out * N_out
                break

            elif isinstance(mj, nn.Linear):
                fan_in = mj.in_features
                fan_out = mj.out_features
                total_synapses = fan_in * fan_out
                break

        if total_synapses == 0:
            fanout = 0.0
        else:
            fanout = total_synapses / neurons_l

        name = f"IAF_{i}"
        iaf_infos.append((name, fanout))

    return iaf_infos


########################################
# 5. SynOps 统计（包括输入层 + 各 IAF 层）
########################################
def estimate_scnn_synops_per_dataset(
    scnn_model,
    dataset,
    device,
    n_time_steps=30,
    in_c=1,
    in_h=20,
    in_w=20,
):
    """
    严格按 Sorbaro et al. (2019)：
      s^l = f_out^l * sum_i s_i^l

    这里包括：
      1) 输入层 → Conv1 的 SynOps（把输入 x 视为一层，有 spike 数）
      2) 各 IAF 层 → 下游 Conv/FC 的 SynOps（MultiSpike 输出为 spike 数）
    """

    scnn_model.eval()
    modules = list(scnn_model.modules())

    # 1) 先算每个 IAF 层的 fan-out
    iaf_infos = compute_iaf_fanouts_sorbaro(scnn_model, in_c=in_c, in_h=in_h, in_w=in_w)
    iaf_fanout_dict = {name: fanout for name, fanout in iaf_infos}

    # 2) 找到第一层 Conv2d (Conv1)，用于“输入层 fan-out”
    shapes = compute_module_shapes(scnn_model, in_c=in_c, in_h=in_h, in_w=in_w)
    conv1_idx = None
    conv1 = None
    for i, m in enumerate(modules):
        if isinstance(m, nn.Conv2d):
            conv1_idx = i
            conv1 = m
            break
    if conv1_idx is None or conv1 is None:
        raise RuntimeError("没有找到第一层 Conv2d，无法计算输入层 fan-out")

    # 输入层神经元数（每个时间步）
    N_input_neurons = in_c * in_h * in_w  # 1*20*20 = 400

    # 根据 Conv1 参数和输入尺寸计算“输入层→Conv1 的总突触数”
    C_in = conv1.in_channels
    k_h, k_w = conv1.kernel_size
    s_h, s_w = conv1.stride
    p_h, p_w = conv1.padding

    H_out1 = (in_h + 2 * p_h - k_h) // s_h + 1
    W_out1 = (in_w + 2 * p_w - k_w) // s_w + 1

    fan_in_per_out1 = C_in * k_h * k_w
    N_out1 = conv1.out_channels * H_out1 * W_out1
    total_synapses_input = fan_in_per_out1 * N_out1

    fanout_input = total_synapses_input / N_input_neurons

    # 3) 注册 IAF 层 hook，累积每层 MultiSpike 的脉冲
    spike_stats = {}  # name -> {"spikes": float, "total": int}

    def make_hook(name):
        def hook(module, inp, out):
            # MultiSpike 输出 out：每个位置是该时间步的脉冲个数（0,1,2,...）
            spikes = torch.clamp(out, min=0).to(torch.float32)
            d = spike_stats.setdefault(name, {"spikes": 0.0, "total": 0})
            d["spikes"] += spikes.sum().item()
            d["total"] += spikes.numel()
        return hook

    for i, m in enumerate(modules):
        if isinstance(m, sl.IAFSqueeze):
            name = f"IAF_{i}"
            if name in iaf_fanout_dict:
                m.register_forward_hook(make_hook(name))

    # 4) 在整个数据集上跑一遍 SCNN，统计：
    #    - 输入层的总“脉冲”（所有样本所有时间步的 x.sum()）
    #    - 各 IAF 层的总脉冲（通过 hook）
    n_samples = len(dataset)
    print(f"🔹 在整个数据集上统计 SCNN 脉冲，总样本数 = {n_samples}")

    input_spikes_total = 0.0
    input_elems_total = 0

    with torch.no_grad():
        for idx in tqdm(range(n_samples), desc="Accumulating spikes"):
            x, _ = dataset[idx]            # x: (T,1,20,20)
            x = x.to(device=device, dtype=torch.float32)

            # 输入层“脉冲数”：直接把事件计数当作 spike 数
            input_spikes_total += x.sum().item()
            input_elems_total += x.numel()

            sinabs.reset_states(scnn_model)
            x_net = x.reshape(-1, 1, in_h, in_w)   # (T,1,20,20)，batch_size=1
            _ = scnn_model(x_net)

    # 5) 计算输入层 SynOps
    if input_elems_total > 0:
        input_rate = input_spikes_total / input_elems_total
    else:
        input_rate = 0.0

    synops_input = input_spikes_total * fanout_input

    # 6) 按 Sorbaro 公式，计算各 IAF 层的放电率 & SynOps
    layer_rates = {}
    layer_synops = {}
    total_spikes_iaf = 0.0
    total_elems_iaf = 0
    total_synops_all = synops_input  # 先加上输入层

    for name, fanout in iaf_fanout_dict.items():
        s = spike_stats.get(name, {"spikes": 0.0, "total": 0})
        spikes = s["spikes"]     # 真实脉冲总数（MultiSpike）
        elems = s["total"]       # 元素总数 = 样本数 * 时间步 * 神经元数

        if elems > 0:
            rate = spikes / elems
        else:
            rate = 0.0

        layer_rates[name] = rate
        total_spikes_iaf += spikes
        total_elems_iaf += elems

        if fanout > 0 and spikes > 0:
            synops_l = spikes * fanout
        else:
            synops_l = 0.0

        layer_synops[name] = synops_l
        total_synops_all += synops_l

    avg_rate_iaf = total_spikes_iaf / total_elems_iaf if total_elems_iaf > 0 else 0.0

    # 返回详细统计
    input_stats = {
        "fanout": fanout_input,
        "spikes": input_spikes_total,
        "rate": input_rate,
        "synops": synops_input,
    }
    return input_stats, layer_rates, layer_synops, avg_rate_iaf, total_spikes_iaf, total_synops_all


########################################
# 6. 主程序：只统计 SCNN SynOps
########################################
if __name__ == "__main__":
    test_path = "E:/incipient_dataset/nwtest_20"
    scnn_model_path = "E:/incipient_dataset/test_code/sel_modele44.pth"

    n_time_steps = 30
    in_c, in_h, in_w = 1, 20, 20

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"🖥️ 使用设备: {device}")

    # SCNN（batch_size=1）
    scnn = build_scnn(batch_size=1, num_classes=3).to(device)
    state_dict_scnn = torch.load(scnn_model_path, map_location=device)
    state_dict_scnn = {k: v for k, v in state_dict_scnn.items() if "v_mem" not in k}
    scnn.load_state_dict(state_dict_scnn, strict=False)
    scnn.eval()

    print(f"\n📦 SCNN 参数量 = {count_parameters(scnn):,d}")

    # 数据集
    snn_dataset = CustomEventDataset(test_path, num_time_bins=n_time_steps)

    # 只统计 SCNN 的 SynOps（包含输入层）
    input_stats, layer_rates, layer_synops, avg_rate_iaf, total_spikes_iaf, total_synops_all = \
        estimate_scnn_synops_per_dataset(
            scnn,
            snn_dataset,
            device,
            n_time_steps=n_time_steps,
            in_c=in_c,
            in_h=in_h,
            in_w=in_w,
        )

    print("\n🔸 输入层（事件 → Conv1）统计：")
    print(f"  fan-out_input = {input_stats['fanout']:.2f}")
    print(f"  total input spikes = {input_stats['spikes']:.2e}")
    print(f"  avg input rate     = {input_stats['rate']:.6f}")
    print(f"  SynOps_input       ≈ {input_stats['synops']:.2e}")

    print("\n📈 各 IAF 层放电率 & SynOps（Sorbaro 公式）：")
    for name in sorted(layer_rates.keys()):
        synops_total = layer_synops[name]
        synops_per_seq = synops_total / len(snn_dataset) if len(snn_dataset) > 0 else 0.0
        print(f"  {name}: rate = {layer_rates[name]:.6f}, "
              f"SynOps_total ≈ {synops_total:.2e}, "
              f"SynOps_per_seq ≈ {synops_per_seq:.2e}")

    print(f"\n📈 所有 IAF 层整体平均放电率: {avg_rate_iaf:.6f}")
    print(f"🔢 所有 IAF 层总 spike 数（MultiSpike）: {total_spikes_iaf:.2e}")

    avg_synops_per_seq_all = total_synops_all / len(snn_dataset) if len(snn_dataset) > 0 else 0.0
    print("\n⚡ SCNN SynOps 近似（整套数据，含输入层 + 所有 IAF 层）：")
    print(f"  Total SynOps over dataset ≈ {total_synops_all:.2e}")
    print(f"  Avg SynOps per sequence   ≈ {avg_synops_per_seq_all:.2e}")
    print(f"  ≈ {avg_synops_per_seq_all/1e6:.3f} MSynOps / sequence")

    print("\n✅ 完成：当前脚本只统计 SCNN 的 SynOps，且计算方式与 Sorbaro et al. (2019) 一致。")