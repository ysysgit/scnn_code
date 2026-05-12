import os
import pickle
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from torch.optim import SGD
from tqdm import tqdm
from torch.nn import CrossEntropyLoss
import sinabs.layers as sl
import sinabs
from torch import nn
from sinabs.activation.surrogate_gradient_fn import PeriodicExponential
from sinabs.hooks import register_synops_hooks, firing_rate_hook
import torch.nn.functional as F
import sinabs.activation as sina
from sinabs.activation import MultiSpike
#######################################################################################################
#######################################################################################################
class CustomEventDataset(Dataset):
    def __init__(self, path, num_target_bins=30):
        super(CustomEventDataset, self).__init__()
        self.path = path
        self.num_time_bins = 30
        self.num_target_bins = num_target_bins
        self.samples = [
            os.path.join(self.path, file) for file in os.listdir(self.path)
            if os.path.isfile(os.path.join(self.path, file)) and file.endswith(".pkl")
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
            raise ValueError(f"❌ {file_path} : {spike_tensor.shape}, expect (1, 20, 20, 30)")
        spike_tensor = spike_tensor.permute(3, 0, 1, 2)
        # spike_tensor = spike_tensor.reshape(30, -1)
        if "nonslip" in file_path:
            label = 0
        elif "incipientslip" in file_path:
            label = 1
        elif "grossslip" in file_path:
            label = 2
        else:
            raise ValueError(f"⚠")
        return spike_tensor, torch.tensor(label, dtype=torch.float32)
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    #######################################################################################################
    epochs = 200
    lr = 1e-3
    batch_size = 32
    num_workers = 4
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        current_device = torch.device(device)
        print(f"🖥️ : {current_device.index}")
        print(f"📛 : {torch.cuda.get_device_name(current_device)}")
    else:
        print("CPU")
    train_path = "/home/Data/NeuroTac_DVXplorer/horizontal_shear/" \
                 "ss1/nwtrain_20"
    test_path = "/home/Data/NeuroTac_DVXplorer/horizontal_shear/" \
                "ss1/nwval_20"
    train_dataset = CustomEventDataset(train_path, num_target_bins=30)
    test_dataset = CustomEventDataset(test_path, num_target_bins=30)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=True,
                                  shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=True,
                                 shuffle=False)

    snn_bptt = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=32,
                    min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
        # nn.Conv2d(16, 16, kernel_size=1),
        # nn.BatchNorm2d(16),
        # sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=64,
        #             min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
        nn.Conv2d(16, 32, 3, padding=1, stride=2),
        nn.BatchNorm2d(32),
        sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=32,
                    min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
        nn.Flatten(),
        nn.Linear(32 * 10 * 10, 128),
        sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=32,
                    min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
        nn.Linear(128, 3),
        sl.IAFSqueeze(spike_threshold=2.0, spike_fn=MultiSpike, batch_size=32,
                    min_v_mem=-1.0, surrogate_grad_fn=PeriodicExponential()),
    ).to(device)

    optimizer = torch.optim.AdamW(snn_bptt.parameters(), lr=0.0001, weight_decay=1e-4)
    criterion = CrossEntropyLoss()
    best_accuracy = 0.0
    n_time_steps = 30
    for e in range(epochs):
        snn_bptt.train()
        train_p_bar = tqdm(train_dataloader, desc=f"Epoch {e} Training")
        train_loss = 0.0
        train_correct_predictions = []
        for data, label in train_p_bar:
            # reshape the input from [Batch, Time, Channel, Height, Width] into [Batch*Time, Channel, Height, Width]
            data = data.reshape(-1, 1, 20, 20).to(dtype=torch.float, device=device)
            label = label.to(dtype=torch.long, device=device)
            # forward
            optimizer.zero_grad()
            sinabs.zero_grad(snn_bptt)
            sinabs.reset_states(snn_bptt)
            output = snn_bptt(data)
            output = output.reshape(batch_size, n_time_steps, -1)
            output = output.sum(dim=1)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()
            for layer in snn_bptt.modules():
                if isinstance(layer, sl.StatefulLayer):
                    for _, buffer in layer.named_buffers():
                        buffer.detach_()
            train_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            train_correct_predictions.append(pred.eq(label.view_as(pred)))
        train_loss /= len(train_dataloader)
        train_correct_predictions = torch.cat(train_correct_predictions)
        train_accuracy = train_correct_predictions.sum().item() / len(train_correct_predictions) * 100
        snn_bptt.eval()
        test_loss = 0.0
        test_correct_predictions = []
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
                loss = criterion(output, label)
                test_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                test_correct_predictions.append(pred.eq(label.view_as(pred)))
            test_loss /= len(test_dataloader)
            test_correct_predictions = torch.cat(test_correct_predictions)
            test_accuracy = test_correct_predictions.sum().item() / len(test_correct_predictions) * 100
        print(f"\n🚀 Epoch {e} Summary:")
        print(f"🔹 Training Loss: {train_loss:.4f} | Training Accuracy: {train_accuracy:.2f}%")
        print(f"🔹 Testing Loss: {test_loss:.4f} | Testing Accuracy: {test_accuracy:.2f}%\n")
        save_root = "/home/experiments/NeuroTac/NeuroTac_DVXplorer/DOBOT/scnn_model"
        folder_name = f"epoch{e}_train{train_accuracy:.2f}_val{test_accuracy:.2f}"
        epoch_folder = os.path.join(save_root, folder_name)
        os.makedirs(epoch_folder, exist_ok=True)
        epoch_save_path = os.path.join(epoch_folder, "sel_model.pth")
        torch.save(snn_bptt.state_dict(), epoch_save_path)
        print(f"💾 : {epoch_save_path}")


