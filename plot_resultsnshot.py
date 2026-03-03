import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import seaborn as sns
sns.set_theme(style="whitegrid")

chancelevels = {
    "PER": 100/132,
    "NES": 100/89,
    "UHH": 100/27,
    "HSN": 100/19,
    "SSW": 100/96,
    "SNE": 100/56,
}

############################################################################################
# Load the data
data = {}
df = []
for projmode in ['sphere', 'torusN']:
    data[projmode] = {}
    for outdim in [16, 32, 64, 128]:
        data[projmode][outdim] = {1: {}, 5: {}}
        fpath = f"results_saved/results_protoclr_{projmode}_outdim{outdim}_pretrain_koleo0_epochs300_lr0.0005_trial1_last.txt"
        with open(fpath, "rt") as infp:
            whichshot = None
            for curline in infp:
                if curline.startswith("checkpoints"):
                    pass
                elif curline.strip().endswith("-shot"):
                    whichshot = int(curline.split("-")[0])
                else:
                    # Here we're assuming that the line is a results line, since "all other options" are tested.
                    "PER: 0.06928952038288116+-0.00876521971076727"
                    print(curline)
                    whichdataset, therest = curline.split(": ")
                    score = float(therest.split("+-")[0]) * 100
                    data[projmode][outdim][whichshot][whichdataset] = score
                    df.append({'projmode': projmode, 'outdim': outdim, 'whichshot': whichshot, 'whichdataset': whichdataset, 'score': score})

df = pd.DataFrame(df)
print(df)

# start a new pdf
pdf = PdfPages(f"plot_evalmeasures_protoclr.pdf")

############################################################################################
# Plot all datasets results separately

for whichshot in [1, 5]:
    subset = df[df.whichshot==whichshot]
    g = sns.catplot(
        data=subset, x="outdim", y='score',
        #data=subset, x="koleo", y=plotstat,
        hue="projmode", palette="YlGnBu_d",
        #hue_order=['sphere', #'torusC',
        #'torusN'],
        markers=['o', #'s',
        '^'],
        col='whichdataset',
        #linestyles=['-', #'--',
        #'-'],
        #linestyle="whichdataset",
        #col="projection_dim",
        capsize=.2,
        kind="point", height=4, aspect=.5,
        linewidth=1, markersize=8,
    )
    g.despine(left=True)

    for whichfacet, whichdataset in enumerate(pd.unique(subset.whichdataset.values)):
        g.axes[0, whichfacet].axhline(chancelevels[whichdataset], color="0.6")

    #g.set_xticklabels(df['projdimlbl'])
    g.set_axis_labels("Dimensionality", f"{whichshot}-shot accuracy (%)")
    ax = plt.gca()
    #ax.set_title(f"        {whichshot}-shot")
    ax.set_ylim(0, 60)
    #ax.set_ylim(10, 35)

    pdf.savefig()
plt.close()
del g


############################################################################################
# Plot average performance, averaged over the different datasets
dfg = pd.DataFrame(df.groupby(['whichshot', 'projmode', 'outdim'])['score'].mean())
dfg.reset_index(inplace=True)

for whichshot in [1, 5]:
    subset = dfg[dfg.whichshot==whichshot]
    g = sns.catplot(
        data=subset, x="outdim", y='score',
        #data=subset, x="koleo", y=plotstat,
        hue="projmode", palette="YlGnBu_d",
        hue_order=['sphere', #'torusC',
        'torusN'],
        markers=['o', #'s',
        '^'], linestyles=['-', #'--',
        '-'],
        #col="projection_dim",
        capsize=.2,
        kind="point", height=4, aspect=1, #.25,
        linewidth=1, markersize=8,
    )
    g.despine(left=True)

    #g.set_xticklabels(df['projdimlbl'])
    g.set_axis_labels("Dimensionality", "Accuracy (%)")
    ax = plt.gca()
    ax.set_title(f"        {whichshot}-shot")
    #ax.set_ylim(0, 40)
    ax.set_ylim(10, 35)

    pdf.savefig()
plt.close()
del g

pdf.close()

