import torch
import torch.nn as nn
import torch.nn.functional as F
from cnn.config import DEVICE


class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature


def calibrate_temperature(model, val_loader):
    model.eval()
    scaler = TemperatureScaling().to(DEVICE)
    optimizer = torch.optim.LBFGS(
        scaler.parameters(), lr=0.01, max_iter=50, tolerance_grad=1e-8,
    )
    nll_loss = nn.CrossEntropyLoss()

    logits_list = []
    targets_list = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            logits_list.append(logits.cpu())
            targets_list.append(y.cpu())

    logits = torch.cat(logits_list)
    targets = torch.cat(targets_list).long()

    def closure():
        optimizer.zero_grad()
        scaled = scaler(logits.to(DEVICE))
        loss = nll_loss(scaled, targets.to(DEVICE))
        loss.backward()
        return loss

    optimizer.step(closure)

    T = scaler.temperature.item()
    print(f"Temperature calibrated: T = {T:.4f}")
    return T
