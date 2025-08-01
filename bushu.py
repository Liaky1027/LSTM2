import torch
import onnx
import onnxruntime
from options import prepare_train_args
from model.model_entry import select_model
import os


args = prepare_train_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = select_model(args)
model_name = '{model}.pth'.format(model=args.model_type)
path = os.path.join(args.model_dir, model_name)
model.load_state_dict(torch.load(path))
model.to(device)
model.eval()
x = torch.randn(1,200,23).to(device)
output = model(x)
print(output)

with torch.no_grad():
    torch.onnx.export(
        model,
        x,
        './ONNX/lstm.onnx',
        opset_version=10,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'},
                      'output': {0: 'batch_size'}}
    )

onnx_model = onnx.load('./ONNX/lstm.onnx')

onnx.checker.check_model(onnx_model)
print("Onnx model is checked")

