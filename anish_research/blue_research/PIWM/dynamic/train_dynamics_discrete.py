import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
from tqdm import tqdm
from lunar_discrete import LunarLanderDynamicsDiscrete

class DiscreteDataset(Dataset):
    def __init__(self, data_dir):
        self.pairs = []
        files = glob.glob(f"{data_dir}/**/*.npz", recursive=True)
        print(f"Loading {len(files)} trajectory files...")
        for f in files:
            try:
                d = np.load(f, allow_pickle=False)
                states = d['lander_raw'].astype(np.float32) # first 6 dims only
                actions = d['action'].astype(np.int64)
                for i in range(len(actions)):
                    self.pairs.append((states[i], actions[i], states[i+1]))
            except Exception as e:
                continue
        print(f"Total (state, action, next_state) pairs: {len(self.pairs)}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        s, a, s_next = self.pairs[idx]
        return (torch.tensor(s),
                torch.tensor(a),
                torch.tensor(s_next))

def main():
    data_dir = '/blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic/data/lunar/lunar_discrete/train'
    save_dir = '/blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic/checkpoints/dynamics_discrete'
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataset = DiscreteDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=4)

    model = LunarLanderDynamicsDiscrete(learnable=True).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    num_epochs = 200

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for s, a, s_next in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            s = s.to(device)
            a = a.to(device)
            s_next = s_next.to(device)

            optimizer.zero_grad()
            pred = model(s, a)
            loss = criterion(pred, s_next)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.6f} | "
              f"main_power: {model.main_engine_power.item():.4f} | "
              f"side_power: {model.side_engine_power.item():.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'loss': avg_loss,
                'main_engine_power': model.main_engine_power.item(),
                'side_engine_power': model.side_engine_power.item(),
            }, f"{save_dir}/best.pt")

    print(f"\nTraining complete!")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Learned main_engine_power: {model.main_engine_power.item():.4f}")
    print(f"Learned side_engine_power: {model.side_engine_power.item():.4f}")

if __name__ == '__main__':
    main()
