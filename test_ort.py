import time
from options import prepare_train_args
import onnx
import onnxruntime as ort
import numpy as np
from data.dataset import TuFangDataset
from plot import Plot
import torch

args = prepare_train_args()
dataset = TuFangDataset(args, is_train = None)
batch = 50
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True)
root = './ONNX/lstm.onnx'
onnx_model = onnx.load(root)
onnx.checker.check_model(onnx_model)
print("ONNX model is valid")

providers = ['CPUExecutionProvider']
# providers = ['CUDAExecutionProvider']

sess = ort.InferenceSession(root, providers=providers)


input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name


for i, (data, label) in enumerate(dataloader):
    data = data.numpy()
    start = time.time()
    y1 = np.array(sess.run([output_name], {input_name: data}))
    end=time.time()-start
    print(end)
    y2 = label.numpy()
    break

x = np.arange(1, batch + 1, 1)
y1 = y1[:,:, -1, :].reshape(batch, -1)
y2 = y2[:, -1, :]
# y1 = y1 * np.array(dataset.scale) / 1000 + np.array(dataset.aipha)
y2 = y2 * np.array(dataset.scale) / 1000 + np.array(dataset.aipha)

name = dataset.output_columns

plt_draw = Plot(0, 73)
plt_draw.plot_show(name, y1, y2, x)

