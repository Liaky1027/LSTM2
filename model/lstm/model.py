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
        self.fc2 = nn.Linear(512, 512)
        self.bn2 = nn.BatchNorm1d(self.num_features)
        self.fc3 = nn.Linear(512, self.output_size)
        self.laynorm = nn.LayerNorm(self.output_size, eps=1e-6)

        self.scale = self.dataset.label_scale
        self.min = self.dataset.label_min

        self._init_weights()  # 初始化权重


    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))  # out: [batch_size, seq_length, hidden_size]
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        out = self.laynorm(out)

        # # 反归一化：使用注册的 buffer 参数 label_min 和 label_scale
        # out = (out / 1000.0) * self.scale.to(out.device) + self.min.to(out.device)

        return out


if __name__ == '__main__':
    args = prepare_train_args()
    x = torch.randn(1, 200, 23)
    lstm = LSTMModel(args)
    y = lstm(x)
    print(y.shape)
