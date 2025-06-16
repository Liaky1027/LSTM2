import torch
import torch.nn as nn


class my_loss(nn.Module):
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta

    def forward(self, outputs, labels):
    # smooth L1 对数据差异做进一步处理，处理速度慢
        # errors = labels - outputs
        # abs_errors = torch.abs(errors)
        # quadratic = torch.clamp(abs_errors, max=self.delta)
        # linear = abs_errors - quadratic
        # loss = 0.5 * quadratic ** 2 + self.delta * linear
        #
        # weights = torch.ones_like(labels, dtype=labels.dtype, device=labels.device)
        # weights[labels >= 10000] = 0.5
        # loss = loss * weights
        #
        # # 计算平均损失
        # mean_loss = torch.mean(loss)
        #
        # return mean_loss
        # weights = torch.ones_like(labels, dtype=labels.dtype, device=labels.device)
        # weights[abs(labels) >= 10000] = 0.5
        # weights[(abs(labels) >= 1000) & (labels < 10000)] = 1.0
        # weights[(abs(labels) >= 100) & (labels < 1000)] = 1.5
        # weights[abs(labels) < 100] = 2.0
        #
        # outputs = torch.log(1000 + outputs)
        # labels = torch.log(1000 + labels)
        # squared_error = (labels - outputs) ** 2
        # squared_error = squared_error * weights
        #
        # # 求得所有样本的平均损失
        # loss = torch.mean(squared_error)
        #
        # return loss
        mse_loss = nn.MSELoss(reduction='none')(outputs, labels)
        weighted_mse_loss = mse_loss
        loss = torch.mean(weighted_mse_loss)

        return loss


if __name__ == '__main__':
    x = torch.tensor([[[1],[3]],[[5],[6]]], dtype=torch.float32)
    label = torch.tensor([[[4],[7]],[[3],[9]]],dtype=torch.float32)
    loss = my_loss()
    l = loss(x,label)
    print(l)
