import argparse
import os


def change_path(path0):
    path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(path, path0)

def parse_tuple(value):
    try:
        return tuple(map(int, value.split(',')))
    except ValueError:
        raise argparse.ArgumentTypeError("输入lstm各项参数，顺序为 'input_size, hidden_size, output_size, num_layers'")


def parse_common_args(parser):
    parser.add_argument('--model_type', type=str, default='lstm', help='used in model_entry.py')
    parser.add_argument('--data_type', type=str, default='eng', help='used in model_entry.py')
    parser.add_argument('--save_prefix', type=str, default='pref', help='some comment for model or test result dir')
    parser.add_argument('--load_model_path', type=str, default='',
                        help='model path for pretrain or test')
    parser.add_argument('--data_root', type=str, default='data/dataset/data3.csv', help='csv data path')
    parser.add_argument('--load_not_strict', action='store_true', help='allow to load only common state dicts')
    parser.add_argument('--gpuid', type=int, default='0')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--lstmsize', type=parse_tuple, default=(23, 256, 79, 4), help='input_size, hidden_size, output_size, num_layers')
    parser.add_argument('--seq_len', type=int, default='200', help='model seq length')
    parser.add_argument('--log_dir', type=str, default='log/lstm', help='log')
    return parser


def parse_train_args(parser):
    parser = parse_common_args(parser)
    parser.add_argument('--resume', type=bool, default=False)
    parser.add_argument('--train_pkl_dir', type=str, default='data/dataset/samples/', help='pkl文件路径')
    parser.add_argument('--val_pkl_dir', type=str, default='data/dataset/samples/', help='pkl文件路径')
    # parser.add_argument('--pkl_dir', type=str, default='dataset/samples/', help='pkl文件路径')
    parser.add_argument('--norm_dir', type=str, default='data/dataset/', help='norm文件路径')
    parser.add_argument('--dataset_dir', type=str, default='data/dataset/', help='norm文件路径')
    parser.add_argument('--data_csv', type=str, default='data5.csv', help='norm文件路径')
    parser.add_argument('--lr', type=float, default=0.0005, help='learning rate')    #优化器学习率  0.01  0.001
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum for sgd, alpha parameter for adam')
    parser.add_argument('--beta', default=0.999, type=float, metavar='M',
                        help='beta parameters for adam')
    parser.add_argument('--weight-decay', '--wd', default=0, type=float,
                        metavar='W', help='weight decay')
    parser.add_argument('--print_freq', type=int, default=1000)
    parser.add_argument('--model_dir', type=str, default='', help='leave blank, auto generated')
    parser.add_argument('--batch_size', type=int, default=128)   #128 64 32
    parser.add_argument('--epochs', type=int, default=1000000)
    parser.add_argument('--useval', action='store_true')
    return parser


def parse_test_args(parser):
    parser = parse_common_args(parser)
    parser.add_argument('--save_viz', action='store_true', help='save viz result in eval or not')
    parser.add_argument('--result_dir', type=str, default='', help='leave blank, auto generated')
    return parser


def get_train_args():
    parser = argparse.ArgumentParser()
    parser = parse_train_args(parser)
    args = parser.parse_args()
    return args


def get_test_args():
    parser = argparse.ArgumentParser()
    parser = parse_test_args(parser)
    args = parser.parse_args()
    return args


def get_train_model_dir(args):
    model_dir = os.path.join('checkpoints', args.model_type + '_' + args.save_prefix)
    if not os.path.exists(model_dir):
        os.system('mkdir -p ' + model_dir)
    args.model_dir = model_dir


def get_test_result_dir(args):
    ext = os.path.basename(args.load_model_path).split('.')[-1]
    model_dir = args.load_model_path.replace(ext, '')
    val_info = os.path.basename(os.path.dirname(args.val_list)) + '_' + os.path.basename(args.val_list.replace('.txt', ''))
    result_dir = os.path.join(model_dir, val_info + '_' + args.save_prefix)
    if not os.path.exists(result_dir):
        os.system('mkdir -p ' + result_dir)
    args.result_dir = result_dir


def save_args(args, save_dir):
    args_path = os.path.join(save_dir, 'args.txt')
    with open(args_path, 'w') as fd:
        fd.write(str(args).replace(', ', ',\n'))


def prepare_train_args():
    args = get_train_args()
    get_train_model_dir(args)
    save_args(args, args.model_dir)
    return args


def prepare_test_args():
    args = get_test_args()
    get_test_result_dir(args)
    save_args(args, args.result_dir)
    return args


if __name__ == '__main__':
    train_args = get_train_args()
    test_args = get_test_args()
