import os
import torch
import logging

class log:
    def __init__(self,args):
        self.args = args
        self.logger = logging.getLogger(args.model_type)
        self.logger.setLevel('INFO')
        self.filename = args.model_type + '.txt'
        self.filehander = logging.FileHandler(filename=os.path.join(args.log_dir, self.filename))
        self.formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        self.filehander.setFormatter(self.formatter)
        self.logger.addHandler(self.filehander)
        self.model_dir = args.model_dir

    def log_string(self,str):
        self.logger.info(str)
        print(str)

    def save_check_point(self, model, epoch, step=0):
        # model_name = 'epoch_{epoch}.pth'.format(epoch=epoch)
        model_name = '{model}.pth'.format(model=self.args.model_type)
        path = os.path.join(self.model_dir, model_name)
        # don't save model, which depends on python path
        # save model state dict
        torch.save(model.state_dict(), path)
        print(f'save路径：{path}')

class Recoder:
    def __init__(self):
        self.metrics = {}

    def record(self, name, value):
        if name in self.metrics.keys():
            self.metrics[name].append(value)
        else:
            self.metrics[name] = [value]

    def summary(self):
        kvs = {}
        for key in self.metrics.keys():
            kvs[key] = sum(self.metrics[key]) / len(self.metrics[key])
            del self.metrics[key][:]
            self.metrics[key] = []
        return kvs


# class Logger:
#     def __init__(self, args):
#         self.writer = SummaryWriter(args.model_dir)
#         self.recoder = Recoder()
#
#
#     def tensor2img(self, tensor):
#         # implement according to your data, for example call viz.py
#         return tensor.detach().numpy()
#
#     def record_scalar(self, name, value):
#         self.recoder.record(name, value)
#
#     def save_curves(self, epoch):
#         kvs = self.recoder.summary()
#         for key in kvs.keys():
#             self.writer.add_scalar(key, kvs[key], epoch)
#
#     def save_imgs(self, names2imgs, epoch):
#         for name in names2imgs.keys():
#             self.writer.add_image(name, self.tensor2img(names2imgs[name]), epoch)


