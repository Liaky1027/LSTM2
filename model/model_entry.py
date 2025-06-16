from model.lstm.model import LSTMModel
import torch.nn as nn


def select_model(args):
    type2model = {
        'lstm': LSTMModel(args),
    }
    model = type2model[args.model_type]
    return model


def equip_multi_gpu(model, args):
    model = nn.DataParallel(model, device_ids=args.gpus)
    return model