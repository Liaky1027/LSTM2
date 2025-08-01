import matplotlib.pyplot as plt
from data.dataset import TuFangDatasetFromPkl
from model.model_entry import select_model
from options import prepare_train_args
import torch
import numpy as np
import os
from data.dataset_csv import TuFangDatasetFromCsv


class Plot():
    def __init__(self, start=0, end=0):
        self.start = start
        self.end = end
        self.num_images = np.arange(self.start, self.end)

    def plot_show(self, name, y1, y2, x):
        rows = 2
        cols = 2

        for start_idx in range(0, len(self.num_images), rows * cols):
            end_idx = min(start_idx + (rows * cols), len(self.num_images))
            fig, axs = plt.subplots(rows, cols, figsize=(10, 8))
            axs = axs.flatten()

            for idx, i in enumerate(self.num_images[start_idx:end_idx]):
                ax = axs[idx]
                ax.plot(x, y1[:, i], label=f"pred{name[i]}")
                ax.plot(x, y2[:, i], label=name[i])
                ax.legend()
                ax.set_title(f"Plot {name[i]}")
                # ax.set_ylim(-500, 500)

            plt.tight_layout()
            plt.show()


if __name__ == '__main__':
    args = prepare_train_args()
    dataset = TuFangDatasetFromCsv(args)
    batch = 750
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=False)
    model = select_model(args)
    model_name = '{model}.pth'.format(model=args.model_type)
    path = os.path.join(args.model_dir, model_name)
    model.load_state_dict(torch.load(path))
    model.eval()

    for i, (data, label) in enumerate(dataloader):
        y1 = model(data)
        y2 = label
        break

    x = np.arange(1, batch + 1, 1)
    y1 = y1[:, -1, :].detach().numpy()
    y2 = y2[:, -1, :].detach().numpy()
    # y1=  y1 * dataset.label_scale.numpy()/1000 + dataset.label_min.numpy()
    # y2 = y2 * dataset.label_scale.numpy()/1000 + dataset.label_min.numpy()
    # np.savetxt('scale.txt',dataset.scale.numpy())
    # np.savetxt('alpha.txt', dataset.scale.numpy())

    name = dataset.output_columns

    plt_draw = Plot(0, args.lstmsize[2])
    plt_draw.plot_show(name, y1, y2, x)
