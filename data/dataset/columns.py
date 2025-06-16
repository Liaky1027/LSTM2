import numpy as np
import pandas as pd

with open('input_columns.csv', 'r') as file:
    line = file.readline().strip()
    column_names = line.split()

