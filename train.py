import torch.optim
import torch.utils.data
from model.model_entry import select_model
from options import prepare_train_args
from utils.logger import *
from loss import my_loss
import os
import time
import sys
from data.dataset import TuFangDataset
class Trainer:
    def __init__(self):
        args = prepare_train_args()
        self.args = args
        torch.manual_seed(args.seed)
        self.logger = log(args)
        self.logger.log_string('START TRAIN')
        self.train_dataset = TuFangDataset(args, is_train=True)
        self.val_dataset = TuFangDataset(args, is_train=False)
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
                model_name = '{model}.pth'.format(model=self.args.model_type)
                path = os.path.join(args.model_dir, model_name)
                state_dict = torch.load(path)
                state_dict = {k: v for k, v in state_dict.items() if k in self.model.state_dict()}
                # state_dict["laynorm.weight"] = torch.ones_like(self.model.laynorm.weight)
                # state_dict["laynorm.bias"] = torch.zeros_like(self.model.laynorm.bias)
                self.model.load_state_dict(state_dict)
                self.logger.log_string('use pretrained model,路径为{}'.format(path))
        else:
            self.device = torch.device('cpu')
            self.logger.log_string('使用cpu训练')
            if args.resume:
                model_name = '{model}.pth'.format(model=self.args.model_type)
                path = os.path.join(args.model_dir, model_name)
                self.logger.log_string('use pretrained model,路径为{}'.format(path))
                state_dict = torch.load(path, map_location=torch.device('cpu'))
                self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.useval = args.useval
        self.crit = my_loss()
        self.loss_less = sys.maxsize
    def train(self):
        for epoch in range(self.args.epochs):
            loss_item = 0
            # train for one epoch
            loss_item = self.train_per_epoch(epoch,loss_item)
            print(f'the loss of this epoch is {loss_item}, best loss is {self.loss_less}')
            if self.useval:
                self.val_per_epoch(epoch)
            if loss_item < self.loss_less:
                print('save!')
                self.loss_less = loss_item
                self.logger.save_check_point(self.model, epoch)

    def train_per_epoch(self, epoch,loss_item):
        # switch to train mode
        self.model.train()
        start = time.time()
        for i, data in enumerate(self.train_loader):
            img, pred, label = self.step(data)
            loss = self.crit(pred,label)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            loss_item += loss.item()
            if i % self.args.print_freq == 0:
                self.logger.log_string('Train: Epoch {} batch {} Loss {}'.format(epoch, i, loss_item))
        return loss_item
    def val_per_epoch(self, epoch):
        self.model.eval()
        loss_item = 0
        for i, data in enumerate(self.val_loader):
            img, pred, label = self.step(data)
            loss = self.crit(pred, label)
            loss_item += loss.item()
        self.logger.log_string('val: Epoch {} Loss {}'.format(epoch, loss_item))

    def step(self, data):
        input, label = data
        # warp input
        input = input.to(self.device)
        label = label.to(self.device)

        # compute output
        pred = self.model(input)
        return input, pred, label



def main():
    trainer = Trainer()
    trainer.train()


if __name__ == '__main__':
    main()
