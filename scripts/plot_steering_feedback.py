"""Plot first-episode balance and propulsion from stored feedback experiments."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="+")
    for folder in p.parse_args().directories:
        run = json.loads((folder / "run.json").read_text())
        report = json.loads((folder / "summary.json").read_text())
        selected = [0]
        for basis in dict.fromkeys(g["basis"] for g in report["groups"] if g["basis"]):
            ids = [i for i,g in enumerate(report["groups"]) if g["basis"]==basis and g["sign"]<0]
            # Completion first, retain pedaling power, then minimize average worst roll.
            def rank(i):
                g = report["groups"][i]
                return (g["completed"], g["mean_foot_work_J"]>=2*g["mean_seconds"],
                        -g["mean_max_abs_roll_rad"])
            selected.extend(ids if len(ids)<=2 else [max(ids,key=rank)])
        fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
        with np.load(folder / "states.npz") as s:
            t=s["time_s"]
            for j in selected:
                group=report["groups"][j]
                ids=slice(j*run["pairs"],(j+1)*run["pairs"])
                label=group["name"].replace("_basis","").replace("_s-1","")
                alive=s["active"][:,ids]
                for ax,key,factor in [(axes[0,0],"roll_rad",180/np.pi),
                                      (axes[0,2],"steer_rad",180/np.pi),
                                      (axes[1,0],"speed_mps",1),
                                      (axes[1,1],"foot_work_J",1),
                                      (axes[1,2],"rear_work_J",1)]:
                    values=s[key][:,ids]*factor
                    if key=="roll_rad": values=np.abs(values)
                    ax.plot(t,np.ma.masked_array(values,~alive).mean(1),label=label)
                survival=np.zeros(len(t))
                for row in group["episodes_detail"]:
                    survival += t<=row["seconds"]+1e-8 if row["completed"] else t<row["seconds"]-1e-8
                axes[0,1].step(t,survival,label=label)
        titles=["Mean absolute roll (active)","Surviving first episodes","Mean steering (active)",
                "Mean forward speed (active)","Mean foot net work (active)","Mean rear drive work (active)"]
        units=["degrees","episodes","degrees","m/s","J","J"]
        for ax,title,unit in zip(axes.flat,titles,units,strict=True):
            ax.set(title=title,xlabel="Time (s)",ylabel=unit)
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        axes[0,1].set_ylim(-.5,run["pairs"]+.5)
        fig.suptitle(f"Free frame | support {run['task']['support_strength']:g} | frozen legs | motor OFF | {run['pairs']} paired starts")
        fig.savefig(folder/"feedback_comparison.png",dpi=160)
        plt.close(fig)
        print(folder/"feedback_comparison.png")


if __name__=="__main__":
    main()
