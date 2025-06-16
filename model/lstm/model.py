import torch
import torch.nn as nn
import torch.nn.functional as F
from options import prepare_train_args
from data.dataset import TuFangDataset

class LSTMModel(nn.Module):
    def __init__(self, args):
        super(LSTMModel, self).__init__()
        self.dataset = TuFangDataset(args)
        self.num_features = args.seq_len
        self.input_size, self.hidden_size, self.output_size, self.num_layers = args.lstmsize
        self.lstm = nn.LSTM(self.input_size, self.hidden_size, self.num_layers, batch_first=True)
        self.fc1 = nn.Linear(self.hidden_size, 512)
        # self.bn1 = nn.BatchNorm1d(self.num_features, 512)
        self.fc2 = nn.Linear(512, 512)
        # self.bn2 = nn.BatchNorm1d(self.num_features, 512)
        self.fc3 = nn.Linear(512, self.output_size)
        # self.laynorm = nn.LayerNorm(self.output_size, eps=1e-6)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))  # out: [batch_size, seq_length, hidden_size]
        # out = F.dropout(out, p=0.1)
        out = F.relu(self.fc1(out))
        # out = F.relu(self.fc1(out))
        # out = F.dropout(out, p=0.1)
        # out = F.relu(self.bn2(self.fc2(out)))
        out = F.relu(self.fc2(out))
        # out = F.dropout(out, p=0.1)
        out = self.fc3(out)  # out: [batch_size, seq_length, output_size]
        # out= self.laynorm(out)
        # out = out * self.dataset.scale.to(x.device) / 1000 + self.dataset.aipha.to(x.device)
        return out


if __name__ == '__main__':
    args = prepare_train_args()
    x = torch.randn(1,200,23)
    lstm = LSTMModel(args)
    y = lstm(x)
    print(y.shape)