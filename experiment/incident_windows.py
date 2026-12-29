"""Observational window check. See INCIDENTS.md for design and source."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
SHA = "6294e29a311647306bfdfc85783f7df66517c197b9cd49aa5ee36ba9c525d1d6"


def read_log(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive. Check source version before comparing results.")
    dates = ["opened_at", "resolved_at", "closed_at"]
    events = pd.read_csv(path, usecols=["number", "reopen_count"] + dates)
    cases = events.groupby("number")
    assert len(events) == 141712 and len(cases) == 24918
    assert (cases[dates].nunique() == 1).all().all()
    log = cases[dates].first().replace("?", pd.NA)
    for key in dates:
        log[key] = pd.to_datetime(log[key], format="%d/%m/%Y %H:%M")
    assert log.resolved_at.isna().sum() == 1556
    assert (log.closed_at >= log.opened_at).all()
    known = log.dropna()
    assert ((known.opened_at <= known.resolved_at) & (known.resolved_at <= known.closed_at)).all()
    log["reopened"] = cases.reopen_count.max() > 0
    return log


def measure(start, end, day, hour, arrivals_only):
    a = np.datetime64(day) + np.timedelta64(hour, "h")
    b = a + np.timedelta64(8, "h")
    mask = (start >= a) if arrivals_only else np.ones(len(start), dtype=bool)
    # Half-open case intervals. Count at b includes new events exactly at b.
    if arrivals_only:
        mask &= start < b
    x, y = start[mask], end[mask]
    minutes = (np.minimum(y,b) - np.maximum(x,a)) / np.timedelta64(1,"m")
    area = int(np.maximum(minutes,0).sum())
    def count(t):
        return int(((x <= t) & (y > t)).sum())
    return count(a), count(a+np.timedelta64(4,"h")), count(b), area


def compare(log):
    rows = []
    for rule, subset, end in [
        ("resolved",log.dropna(), "resolved_at"),
        ("closed",log,"closed_at"),
        ("closed_known",log.dropna(),"closed_at"),
        ("no_reopens",log.dropna().loc[~log.reopened],"resolved_at"),
        ("new_only",log.dropna(),"resolved_at"),
    ]:
        x,y = subset.opened_at.to_numpy(),subset[end].to_numpy()
        for hour in (9,8,10):
            for week in range(0,12,2):
                for weekday in range(5):
                    d = pd.Timestamp("2016-03-07")+pd.Timedelta(days=week*7+weekday)
                    dates = [d,d+pd.Timedelta(days=7)]
                    pair = [measure(x,y,t,hour,rule=="new_only") for t in dates]
                    before,mid,close,area = np.subtract(pair[1],pair[0]).tolist()
                    rows.append(dict(rule=rule,cases=len(x),hour=hour,first=str(dates[0].date()),
                        second=str(dates[1].date()),first_end=pair[0][2],second_end=pair[1][2],
                        first_minutes=pair[0][3],second_minutes=pair[1][3],
                        start_change=before,mid_change=mid,end_change=close,mean_change=area/480,
                        opposite=close*area<0,tie=close*area==0,
                        opposite_5=close*area<0 and min(abs(close),abs(area)/480)>=5))
    return pd.DataFrame(rows)


def plot(rows,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(3.45,2.42),layout="constrained")
    ax.axhline(0,color="#78818b",lw=.65)
    ax.axvline(0,color="#78818b",lw=.65)
    for flag,marker,color,name in [(False,"o","#315b75","Other"),(True,"D","#bb4925","Opposite")]:
        r=rows[rows.opposite==flag]
        ax.scatter(r.mean_change,r.end_change,marker=marker,c=color,s=16,label=f"{name} ({len(r)})")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Change in mean unresolved tickets, 09:00–17:00",fontsize=8)
    ax.set_ylabel("Change at 17:00",fontsize=8)
    ax.legend(fontsize=7,frameon=False)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"paper/figures/incident-windows.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    log=read_log(args.archive)
    rows=compare(log)
    main=rows.query("rule=='resolved' and hour==9")
    assert len(main)==30 and len(set(main["first"])|set(main.second))==60
    print(rows.groupby(["rule","hour","cases"])[["opposite","tie","opposite_5"]].sum())
    print(main[main.opposite].to_string(index=False))
    rows.to_csv(ROOT/"incident-windows.csv",index=False)
    plot(main,ROOT)
