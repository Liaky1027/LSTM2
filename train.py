import torch.optim
import torch.utils.data
from model.model_entry import select_model
from options import prepare_train_args
from utils.logger import *
from loss import my_loss
import os
import time
import sys
from data.dataset import TuFangDatasetFromPkl
from datetime import datetime

class Trainer:
    def __init__(self):
        args = prepare_train_args()
        self.args = args
        torch.manual_seed(args.seed)
        self.logger = log(args)
        self.logger.log_string('START TRAIN')
        self.train_dataset = TuFangDatasetFromPkl(args, is_train=True)
        self.val_dataset = TuFangDatasetFromPkl(args, is_train=False)
        self.train_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=args.batch_size, shuffle=True)
        self.val_loader = torch.utils.data.DataLoader(self.val_dataset, batch_size=args.batch_size, shuffle=True)
        self.model = select_model(args)
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.args.lr,
                                          betas=(self.args.momentum, self.args.beta),
                                          weight_decay=self.args.weight_decay)
        if torch.cuda.is_available():
            self.device = torch.device('cuda:0')
            self.logger.log_string('使用gpu训练')
            if args.resume:
                model_name = f'{self.args.model_type}.pth'
                path = os.path.join(args.model_dir, model_name)
                state_dict = torch.load(path)
                state_dict = {k: v for k, v in state_dict.items() if k in self.model.state_dict()}
                self.model.load_state_dict(state_dict)
                self.logger.log_string(f'use pretrained model,路径为{path}')
        else:
            self.device = torch.device('cpu')
            self.logger.log_string('使用cpu训练')
            if args.resume:
                model_name = f'{self.args.model_type}.pth'
                path = os.path.join(args.model_dir, model_name)
                self.logger.log_string(f'use pretrained model,路径为{path}')
                state_dict = torch.load(path, map_location=torch.device('cpu'))
                self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.useval = args.useval
        self.crit = my_loss()
        self.loss_less = sys.maxsize

    def train(self):
        for epoch in range(1, self.args.epochs + 1):
            epoch_loss = 0
            batch_count = len(self.train_loader)
            self.model.train()
            start_time = time.time()
            for i, data in enumerate(self.train_loader, 1):
                _, pred, label = self.step(data)
                loss = self.crit(pred, label)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

                if i % self.args.print_freq == 0 or i == batch_count:
                    avg_loss = epoch_loss / i
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    log_str = (f"[{now}] Train Epoch: {epoch}/{self.args.epochs} "
                               f"Batch: {i}/{batch_count} "
                               f"Batch Loss: {loss.item():.6f} "
                               f"Avg Loss: {avg_loss:.6f}")
                    self.logger.log_string(log_str)
                    print(log_str)

            epoch_loss_avg = epoch_loss / batch_count
            print(f"Epoch {epoch} finished. Average training loss: {epoch_loss_avg:.6f}, Best loss: {self.loss_less:.6f}")

            if self.useval and epoch % 5 == 0:
                val_loss = self.val_per_epoch(epoch)
                print(f"Validation at Epoch {epoch} - Loss: {val_loss:.6f}")

            if epoch_loss_avg < self.loss_less:
                print('Saving model checkpoint !!!!!!')
                self.loss_less = epoch_loss_avg
                self.logger.save_check_point(self.model, epoch)

    def val_per_epoch(self, epoch):
        self.model.eval()
        val_loss = 0
        val_batches = len(self.val_loader)
        with torch.no_grad():
            for i, data in enumerate(self.val_loader, 1):
                _, pred, label = self.step(data)
                loss = self.crit(pred, label)
                val_loss += loss.item()

        val_loss_avg = val_loss / val_batches
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_str = f"[{now}] Validation Epoch: {epoch} Average Loss: {val_loss_avg:.6f}"
        self.logger.log_string(log_str)
        print(log_str)
        return val_loss_avg

    def step(self, data):
        input, label = data
        input = input.to(self.device)
        label = label.to(self.device)
        pred = self.model(input)
        return input, pred, label


def main():
    trainer = Trainer()
    trainer.train()


if __name__ == '__main__':
    main()
