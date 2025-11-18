import pandas as pd
import matplotlib.pyplot as plt
import glob

files = sorted(glob.glob("iter_*.csv"))

for fname in files:
    df = pd.read_csv(fname)
    plt.figure()
    plt.scatter(df["x"], df["y"], s=20)
    plt.gca().set_aspect("equal", "box")
    plt.title(fname)
    plt.gca().invert_yaxis()
    plt.show()
