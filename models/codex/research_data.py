"""Common information groups for the four-series study. No race-specific addons."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from common_form import FEATURES, FORM, RANK, SCORING, State
from common_model import META
from project_paths import DATA, CACHE
from race_model import read_results, ENTRY_COLUMNS, midpoint
from review_metrics import RACE_KEY

OUT = Path("output/research")
CONDITIONS = {
    "full": (), "venue": ("venue",), "people": ("team","driver"),
    "vehicle": ("vehicle",), "rules": ("rules",), "team": ("team",), "driver": ("driver",),
}
FIELDS = {"venue": ["circuit","course_type","surface"], "team":["team"], "driver":["driver_id"],
          "vehicle":["vehicle_generation"],"rules":["scoring_format"]}
REGIMES = {"vehicle":"vehicle_generation","rules":"scoring_format"}
EXTRAS = ["venue_visits","terrain_share"] + [
    f"{g}_{k}" for g in REGIMES for k in ("recency","experience_delta","form_delta","score_delta")]
RANK_COLS = [*RANK,*(k for k in EXTRAS if k.endswith("_delta"))]
ALL = [*(c for c in FEATURES if c != "sprint"),*EXTRAS]
TEAM = {"team_form","team_long","team_pts","team_current","ewm_team","raw_team"}
BOTH = {"teammate","edge","loyalty"}
TRACK = {"venue","terrain","surface_pts","course_score","circuit_score"}


def dependencies(name):
    c = name.removeprefix("rel_")
    if c in TEAM:
        return {"team"}
    if c in BOTH:
        return {"driver","team"}
    if c in TRACK:
        return {"driver","venue"}
    if c in ("venue_visits","terrain_share"):
        return {"venue"}
    if c in ("size","typical_points","point_pool","round_index","progress"):
        return set()
    for g in REGIMES:
        if c.startswith(g+"_"):
            return {g} if c.endswith("_recency") else {g,"driver"}
    if c in FORM or c in SCORING or c == "spread":
        return {"driver"}
    raise KeyError(name)


def schema(case):
    dropped = set(CONDITIONS[case])
    cols = [c for c in ALL if not dependencies(c) & dropped]
    return [c for c in RANK_COLS if c in cols], cols + META


def mask(rows,case):
    # Drop all affected predictors before fitting and scoring, including the residual anchors.
    out = rows.drop(columns=[c for c in ALL if dependencies(c).intersection(CONDITIONS[case])])
    for c in ("raw_team","raw_long","raw_pts"):
        if c not in out:
            out[c] = 0.
    return out


class StudyState(State):
    def __init__(self):
        super().__init__()
        self.regimes = {k:[] for k in REGIMES}
        self.driver_eras = defaultdict(list)
        self.venues = []
        self.terrains = []

    def update(self,race):
        super().update(race)
        row = race.iloc[0]
        self.venues.append(str(row.circuit))
        self.terrains.append((row.course_type,row.surface))
        for key,col in REGIMES.items():
            self.regimes[key].append((row[col],row.event_date))
        for v in race.itertuples():
            self.driver_eras[v.driver_id].append((v.vehicle_generation,v.scoring_format))

    def extra(self,race):
        r = race.iloc[0]
        out = pd.DataFrame(index=race.index)
        out["venue_visits"] = np.log1p(self.venues.count(str(r.circuit)))
        out["terrain_share"] = self.terrains.count((r.course_type,r.surface))/max(len(self.terrains),1)
        for j,(key,col) in enumerate(REGIMES.items()):
            current = r[col]
            past = self.regimes[key]
            different = [i for i,(v,_) in enumerate(past) if v != current]
            # Relative to the first observed regime. No invented change before the archive.
            values = np.zeros((len(race),4))
            if different:
                first = different[-1]+1
                start = past[first][1] if first<len(past) else r.cutoff_date
                values[:,0] = 2.**(-(r.cutoff_date-start).days/365)
                for i,driver in enumerate(race.driver_id):
                    history = self.drivers[driver][-30:]
                    eras = self.driver_eras[driver][-30:]
                    now = [v for v,e in zip(history,eras,strict=True) if e[j]==current]
                    values[i,1] = np.log1p(len(now))-np.log1p(len(history))
                    for k,idx in ((2,5),(3,7)):
                        base = sum(v[idx] for v in history)/max(1,len(history))
                        values[i,k] = sum(v[idx]-base for v in now)/(len(now)+3)
            out[[c for c in EXTRAS if c.startswith(key+"_")]] = values
        return out


def design(target,history):
    target = target.reset_index(drop=True)
    blocks = []
    for series,group in target.groupby("series"):
        state = StudyState()
        past = history[history.series==series].sort_values(["event_date","round","driver_id"])
        events = iter(past.groupby(RACE_KEY,sort=False))
        event = next(events,None)
        for cutoff, entries in group.groupby("cutoff_date",sort=True):
            while event is not None and event[1].event_date.iloc[0] < cutoff.normalize():
                state.update(event[1])
                event = next(events,None)
            for _,race in entries.groupby(RACE_KEY):
                basic = state.field(race).drop(columns="sprint")
                blocks.append(pd.concat([basic,state.extra(race)],axis=1))
    cols = [*RACE_KEY,"driver_id","event_date","cutoff_date","meeting"]
    cols += [c for c in ("finish","points","podium","attendance") if c in target]
    out = pd.concat([target[cols],pd.concat(blocks).sort_index()],axis=1)
    if not np.isfinite(out[ALL].values).all():
        raise ValueError("Missing feature")
    return out


def season_plan(data):
    plans = []
    for _,season in data[data.season>=2022].groupby(["series","season"]):
        origin = midpoint(season)
        past = season[season.event_date<origin]
        future = season[season.cutoff_date>=origin]
        assert len(past)+len(future)==len(season)
        roster = past.drop_duplicates("driver_id",keep="last")[list(ENTRY_COLUMNS)].copy()
        recent = past.meeting.drop_duplicates().tail(4)
        starts = past[past.meeting.isin(recent)].groupby("driver_id").meeting.nunique()
        roster["attendance"] = roster.driver_id.map(starts).fillna(0)/len(recent)
        cols = [*RACE_KEY,"meeting","event_date","cutoff_date","circuit","course_type","surface",
                "scoring_format","has_sprint"]
        schedule = future[cols].drop_duplicates("round").assign(cutoff_date=origin)
        # Generation is common to the full field throughout each series-season.
        roster["vehicle_generation"] = past.vehicle_generation.iloc[-1]
        plans.append(schedule.merge(roster,how="cross"))
    return pd.concat(plans,ignore_index=True)


def organization_names(data):
    # Numeric team_id distinguishes entries of the same NASCAR organization.
    # Check the meet and driver key, allowing duplicates only if the name agrees.
    table = []
    for source, field in data[data.series.eq("nascar")].groupby("source"):
        year = field.season.iloc[0]
        race_id = source.split("/")[-2]
        path = CACHE/f"nascar-race-{year}-{race_id}.json"
        race = json.loads(path.read_bytes())["weekend_race"][0]
        assert str(race["race_id"]) == race_id and int(race["race_season"]) == year
        names = defaultdict(set)
        for item in race["results"]:
            if item.get("team_name"):
                names[str(item["driver_id"])].add(" ".join(item["team_name"].casefold().split()))
        for row in field.itertuples():
            if len(names[row.driver_id])!=1:
                raise ValueError((race_id,row.driver_id,names[row.driver_id]))
            table.append(dict(season=year,round=row.round,driver_id=row.driver_id,
                              entry_team=row.team,organization=next(iter(names[row.driver_id])),
                              source=source))
    return pd.DataFrame(table)


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    data = read_results(DATA/"races.csv")
    lookup = OUT/"nascar_organizations.csv"
    if not lookup.exists():
        organization_names(data).to_csv(lookup,index=False)
    names = pd.read_csv(lookup,dtype={"driver_id":str,"entry_team":str})
    data = data.merge(names[["source","driver_id","organization"]],on=["source","driver_id"],
                      how="left",validate="many_to_one")
    cup = data.series.eq("nascar")
    assert data.organization.notna().equals(cup)
    data.loc[cup,"team"] = data.loc[cup,"organization"]
    data.groupby(RACE_KEY).agg(entrants=("driver_id","size"),teams=("team","nunique"),
        course_type=("course_type","first"),surface=("surface","first")).to_csv(OUT/"context.csv")
    (OUT/"inputs.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (DATA/"races.csv",lookup)},indent=2),encoding="utf8")
    data["has_sprint"] = 0.
    # Never fill missing teams via driver history in this experiment.
    data["team"] = data.team.fillna("__unreported__")
    for c in ["vehicle_generation","scoring_format","circuit","course_type","surface"]:
        assert data[c].notna().all() and data.groupby(RACE_KEY)[c].nunique().max()==1
    assert data.groupby(["series","season"]).vehicle_generation.nunique().max()==1
    cases = {case:dict(exclude=dropped,ranking=schema(case)[0],points=schema(case)[1])
             for case,dropped in CONDITIONS.items()}
    (OUT/"schema.json").write_text(json.dumps(cases,indent=2),encoding="utf8")
    raw = pd.read_csv(DATA/"races.csv",low_memory=False)
    raw.notna().groupby(raw.series).mean().T.to_csv(OUT/"coverage.csv")
    raw.groupby(["series","season"])[["vehicle_generation","scoring_format"]].first().to_csv(OUT/"eras.csv")
    print("Preparing history and midpoint fields",flush=True)
    races = design(data,data)
    plans = design(season_plan(data),data)
    for name,frame in (("fields",races),("plans",plans)):
        frame.to_csv(OUT/(name+".csv.gz"),index=False)
    return data,races,plans
