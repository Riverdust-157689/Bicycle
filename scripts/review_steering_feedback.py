"""Derive travel, cadence and sustained propulsion from saved first-episode states."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories",type=Path,nargs="+")
    for folder in p.parse_args().directories:
        run=json.loads((folder/"run.json").read_text())
        result=json.loads((folder/"summary.json").read_text())
        model=mujoco.MjModel.from_xml_path(str(folder/"model.xml"))
        data=mujoco.MjData(model)
        root=int(model.joint("bike_root").qposadr[0])
        crank=int(model.joint("crank_spin").qposadr[0])
        frame=model.body("bike_frame").id
        pelvis=model.body("pelvis").id
        def geometry(q):
            data.qpos[:]=q
            mujoco.mj_forward(model,data)
            R=data.xmat[frame].reshape(3,3)
            relative=R.T@(data.xpos[pelvis]-data.xpos[frame])
            return R[:,0].copy(),relative.copy()
        with np.load(folder/"initial_states.npz") as initial, np.load(folder/"states.npz") as s:
            groups=[]
            for group in result["groups"]:
                rows=[]
                for row in group["episodes_detail"]:
                    i=row["world"]
                    ids=np.flatnonzero(s["active"][:,i])
                    end=ids[-1]
                    q0=initial["qpos"][i]
                    q1=s["qpos"][end,i]
                    forward0,pelvis0=geometry(q0)
                    forward1,pelvis1=geometry(q1)
                    delta=q1[root:root+3]-q0[root:root+3]
                    xy=np.vstack([q0[root:root+2],s["qpos"][ids,i,root:root+2]])
                    seconds=row["seconds"]
                    tail=min(seconds,10.)
                    start_index=round((seconds-tail)/run["dt"])-1
                    lateral=np.array([-forward0[1],forward0[0]])
                    lateral/=np.linalg.norm(lateral)
                    metrics=dict(
                        world=i,seconds=seconds,completed=row["completed"],
                        horizontal_displacement_m=float(np.linalg.norm(delta[:2])),
                        forward_projection_m=float(delta@forward0),
                        lateral_displacement_m=float(delta[:2]@lateral),
                        maximum_abs_lateral_m=float(np.max(np.abs((xy-xy[0])@lateral))),
                        horizontal_path_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
                        heading_change_deg=float(np.degrees(np.arctan2(
                            forward0[0]*forward1[1]-forward0[1]*forward1[0],
                            forward0[:2]@forward1[:2]))),
                        pelvis_relative_shift_m=float(np.linalg.norm(pelvis1-pelvis0)),
                        crank_turns=float((q1[crank]-q0[crank])/(2*np.pi)),
                        max_abs_roll_deg=float(np.degrees(row["max_abs_roll_rad"])),
                        tail_seconds=tail,tail_mean_speed_mps=float(s["speed_mps"][start_index+1:end+1,i].mean()),
                        meets_balance_power_criteria=bool(
                            row["completed"] and row["speed_in_band_fraction"]>=.9
                            and row["max_abs_roll_rad"]<=.15 and row["both_hands_fraction"]>=.8
                            and min(row["foot_work_J"],row["rear_work_J"])>=2*seconds))
                    for name in ("foot_work_J","rear_work_J"):
                        base=0 if start_index<0 else float(s[name][start_index,i])
                        metrics[name]=row[name]
                        metrics["tail_"+name.replace("work_J","power_W")]=(row[name]-base)/tail
                    rows.append(metrics)
                numeric=[k for k in rows[0] if k not in ("world","completed","meets_balance_power_criteria")]
                groups.append(dict(name=group["name"],completed=group["completed"],
                                   balance_power_passed=sum(r["meets_balance_power_criteria"] for r in rows),
                                   maximum_roll_deg=max(r["max_abs_roll_deg"] for r in rows),
                                   minimum_tail_foot_power_W=min(r["tail_foot_power_W"] for r in rows),
                                   means={k:float(np.mean([r[k] for r in rows])) for k in numeric},
                                   episodes_detail=rows))
        report=dict(groups=groups,
                    criteria="completed; >=90% time at 1.5..2.5 m/s; max roll<=.15rad; hands>=80%; mean foot/rear power>=2W",
                    geometry="MuJoCo forward kinematics only, no CPU dynamics replay; path uses actual bike free-root xy",
                    power_note="foot=integral(contact crank torque*crank speed); rear=integral(-freewheel actuator force*rear speed); both signed. Arm/waist work and full energy balance were not measured, so these two integrals alone do not establish the source of all propulsion energy")
        (folder/"motion_metrics.json").write_text(json.dumps(report,indent=2)+"\n")
        for g in groups:
            print(folder,g["name"],json.dumps({k:v for k,v in g.items() if k not in ("episodes_detail","name")}))


if __name__=="__main__":
    main()
