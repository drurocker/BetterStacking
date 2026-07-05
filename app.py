from __future__ import annotations

import io, re, math, zipfile, sqlite3, json, os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Drew DFS Command Center v13.14", page_icon="🏆", layout="wide")
st.markdown("""
<style>
/* Mobile-friendly cards/tables */
.lineup-card {
    border: 1px solid rgba(128,128,128,.25);
    border-radius: 14px;
    padding: 12px 14px;
    margin: 10px 0;
    background: rgba(128,128,128,.06);
}
.lineup-title {font-size: 1.05rem; font-weight: 800; margin-bottom: 4px;}
.metric-chip {
    display: inline-block;
    padding: 3px 8px;
    margin: 2px 3px 2px 0;
    border-radius: 999px;
    border: 1px solid rgba(128,128,128,.25);
    font-size: .85rem;
}
.player-line {font-size: .92rem; line-height: 1.35; margin-top: 6px;}
@media (max-width: 760px) {
    .block-container {padding-left: .65rem; padding-right: .65rem;}
    .lineup-card {padding: 10px 11px; margin: 8px 0;}
    .metric-chip {font-size: .78rem; padding: 2px 6px;}
    .player-line {font-size: .86rem;}
}
</style>
""", unsafe_allow_html=True)

ROSTER_COLS = ["SP1","SP2","P","C","1B","2B","3B","SS","OF1","OF2","OF3","OF","UTIL","CPT","FLEX","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5","FLEX6","PG","SG","SF","PF","G"]

TEAM_ALIAS = {"CHW":"CWS","CWS":"CWS","KCR":"KC","KC":"KC","SDP":"SD","SFG":"SF","TBR":"TB","WSN":"WSH","WAS":"WSH","ATH":"OAK"}
def norm_team(x):
    s = str(x).upper().strip()
    return TEAM_ALIAS.get(s, s)

# ballpark, city label, lat, lon, roof flag. Roof parks get reduced weather risk.
TEAM_PARKS = {
"ARI":("Chase Field","Phoenix, AZ",33.4455,-112.0667,True),"ATL":("Truist Park","Atlanta, GA",33.8908,-84.4678,False),"BAL":("Camden Yards","Baltimore, MD",39.2840,-76.6217,False),"BOS":("Fenway Park","Boston, MA",42.3467,-71.0972,False),"CHC":("Wrigley Field","Chicago, IL",41.9484,-87.6553,False),"CWS":("Rate Field","Chicago, IL",41.8300,-87.6339,False),"CIN":("Great American Ball Park","Cincinnati, OH",39.0979,-84.5082,False),"CLE":("Progressive Field","Cleveland, OH",41.4962,-81.6852,False),"COL":("Coors Field","Denver, CO",39.7559,-104.9942,False),"DET":("Comerica Park","Detroit, MI",42.3390,-83.0485,False),"HOU":("Daikin Park","Houston, TX",29.7573,-95.3555,True),"KC":("Kauffman Stadium","Kansas City, MO",39.0517,-94.4803,False),"LAA":("Angel Stadium","Anaheim, CA",33.8003,-117.8827,False),"LAD":("Dodger Stadium","Los Angeles, CA",34.0739,-118.2400,False),"MIA":("loanDepot park","Miami, FL",25.7781,-80.2197,True),"MIL":("American Family Field","Milwaukee, WI",43.0280,-87.9712,True),"MIN":("Target Field","Minneapolis, MN",44.9817,-93.2776,False),"NYM":("Citi Field","Queens, NY",40.7571,-73.8458,False),"NYY":("Yankee Stadium","Bronx, NY",40.8296,-73.9262,False),"OAK":("Sutter Health Park","Sacramento, CA",38.5804,-121.5130,False),"PHI":("Citizens Bank Park","Philadelphia, PA",39.9061,-75.1665,False),"PIT":("PNC Park","Pittsburgh, PA",40.4469,-80.0057,False),"SD":("Petco Park","San Diego, CA",32.7076,-117.1570,False),"SF":("Oracle Park","San Francisco, CA",37.7786,-122.3893,False),"SEA":("T-Mobile Park","Seattle, WA",47.5914,-122.3325,True),"STL":("Busch Stadium","St. Louis, MO",38.6226,-90.1928,False),"TB":("Tropicana Field","St. Petersburg, FL",27.7682,-82.6534,True),"TEX":("Globe Life Field","Arlington, TX",32.7473,-97.0842,True),"TOR":("Rogers Centre","Toronto, ON",43.6414,-79.3894,True),"WSH":("Nationals Park","Washington, DC",38.8730,-77.0074,False)}

WEIGHTS = {
    "CKK": {"Win%":.25,"Finish_percentile":.20,"Lineup Edge":.15,"Geomean":.10,"Diversity":.10,"Weighted Own Fit":.10,"Duplication Score":.05,"median":.05},
    "FPE": {"Win%":.35,"Lineup Edge":.20,"Geomean":.15,"Finish_percentile":.10,"Duplication Score":.10,"Weighted Own Fit":.05,"Diversity":.05},
    "Confidence": {"Finish_percentile":.30,"Geomean":.20,"median":.15,"Lineup Edge Stability":.15,"Diversity":.10,"Weighted Own Fit":.05,"Duplication Score":.05},
}

def clean_cols(df):
    df = df.copy(); df.columns = [str(c).strip() for c in df.columns]; return df

@st.cache_data(show_spinner=False)
def read_csv_from_bytes(data: bytes) -> pd.DataFrame:
    """Cached CSV reader so Streamlit does not reparse every uploaded sheet on each rerun."""
    for enc in ["utf-8", "latin1"]:
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc)
        except Exception:
            pass
    return pd.read_csv(io.BytesIO(data), engine="python")

def read_csv(uploaded):
    return read_csv_from_bytes(uploaded.getvalue())

def classify_file(name: str, df: pd.DataFrame) -> str:
    cols = {str(c).strip().lower() for c in df.columns}
    name_l = name.lower()
    if {"game info","teamabbrev","salary"} <= cols: return "DK Salaries"
    if "matchups" in name_l or {"avg score","avg score l5","trending score"} & cols and {"team","opp"} <= cols: return "MLB Matchups Master"
    if {"names","runs","hr"} <= cols or "park_factors" in name_l: return "Park Factors"
    # Player gamelog sheets from PayDirt/Statcast-style exports.
    # Detect these before Team Gamelogs so they do not get swallowed as generic team stats.
    is_player_log = {"names","player_id","team","date"} <= cols
    if "pitcher_gamelogs" in name_l or (is_player_log and ({"pitches","velocity","hwsr"} & cols)):
        return "Pitcher Gamelogs"
    if "hitter_gamelogs" in name_l or (is_player_log and ({"bip","xslg","xwoba"} & cols) and not ({"pitches","velocity","hwsr"} & cols)):
        return "Hitter Gamelogs"
    if {"xwoba","iso"} & cols and {"team"} <= cols and ({"hardhits","barrels","homeruns","strikeouts"} & cols): return "Team Gamelogs"
    # ROO / projection exports can use either player_names, name, Player, or player name.
    # Important: detect ROO BEFORE scoring sheets because ROO files include percentage columns like 15+%, 2x%, 3x%.
    # Common MLB ROO columns: Player, Position, Order, Team, Opp, Salary, Floor, Median, Ceiling, Ownership, Small Own, Large Own.
    has_player_col = any(c in cols for c in ["player_names", "player", "name", "player name"])
    has_projection_cols = {"position", "team", "salary"} <= cols and any(c in cols for c in ["median", "ceiling", "floor", "projection", "proj", "fpts"])
    has_ownership_cols = any("own" in c for c in cols) or "ownership" in cols
    if has_player_col and has_projection_cols and has_ownership_cols:
        return "ROO Projections"
    # Scoring sheets usually have score/scoring/runs-style team scoring columns, but not player/projection columns.
    is_scoring_by_name = "scoring" in name_l
    is_scoring_by_cols = ("team" in cols and ("score" in cols or any("score" in c for c in cols)) and any("8+" in c or "pct" in c or "%" in c for c in cols))
    if is_scoring_by_name or is_scoring_by_cols:
        return "Scoring %"
    roster_hit = len(set(c.upper() for c in df.columns) & set(ROSTER_COLS))
    pm_metrics = {"win%","finish_percentile","lineup edge","geomean","dupes","diversity","weighted own"}
    if roster_hit >= 4 or len(cols & pm_metrics) >= 3: return "Portfolio Manager"
    return "Unknown"

def pct_rank(s, higher=True):
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum() == 0: return pd.Series(50.0, index=s.index)
    r = x.rank(pct=True)*100
    if not higher: r = 100-r
    return r.fillna(50).clip(0,100)

def weighted_own_fit(s):
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum()==0: return pd.Series(50.0, index=s.index)
    q25,q75=x.quantile(.25),x.quantile(.75); iqr=max(q75-q25,1e-9); target=x.median()-.15*iqr
    return (100-(abs(x-target)/(2.25*iqr)*100)).fillna(50).clip(0,100)

def dupe_score(s):
    x = pd.to_numeric(s, errors="coerce").fillna(0)
    return (100/(1+np.sqrt(np.maximum(x,0)))).clip(0,100)

def edge_stability(s):
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum()==0: return pd.Series(50.0, index=s.index)
    return (pct_rank(x, True) - (abs(x-x.median())/(x.std(ddof=0)+1e-9)*6).clip(0,22)).fillna(50).clip(0,100)

@st.cache_data(show_spinner=False)
def add_scores(df):
    out=clean_cols(df)
    for c in out.columns:
        if c not in ROSTER_COLS: out[c]=out[c]
    idx=out.index
    def get(c): return out[c] if c in out.columns else pd.Series(index=idx, dtype=float)
    norm=pd.DataFrame(index=idx)
    for c in ["Win%","Finish_percentile","Lineup Edge","Geomean","Diversity","median"]: norm[c]=pct_rank(get(c), True)
    norm["Weighted Own Fit"] = weighted_own_fit(out["Weighted Own"] if "Weighted Own" in out.columns else out["Own"] if "Own" in out.columns else pd.Series(index=idx,dtype=float))
    norm["Duplication Score"] = dupe_score(out["Dupes"] if "Dupes" in out.columns else pd.Series(0,index=idx))
    norm["Lineup Edge Stability"] = edge_stability(get("Lineup Edge"))
    for score, w in WEIGHTS.items():
        out[score] = sum(norm[k]*v for k,v in w.items()).round(2).clip(0,100)
    out["PBI"]=(.40*out["CKK"]+.35*out["FPE"]+.25*out["Confidence"]).round(2)
    out["Print Probability"]=(.42*out["FPE"]+.33*out["CKK"]+.15*out["Confidence"]+.10*norm["Duplication Score"]).round(2).clip(0,100)
    out["Decision"] = np.select([(out.CKK>=85)&(out.FPE>=80)&(out.Confidence>=75),(out.CKK>=72)&(out.FPE>=70),(out.CKK>=60)|(out.FPE>=65)], ["🟢 Play","🟡 Strong GPP","🟠 Fringe"], "🔴 Rebuild")
    return out

def parse_game_info(value: str) -> Tuple[Optional[str],Optional[str],str]:
    s=str(value).upper().strip()
    # DK usually: PHI@NYM 07/01/2026 07:10PM ET
    m=re.search(r'([A-Z]{2,3})\s*@\s*([A-Z]{2,3})', s)
    if not m: return None,None,"Unknown"
    away,home=norm_team(m.group(1)),norm_team(m.group(2))
    return away,home,f"{away} @ {home}"



def extract_game_dates_from_dk(dk: Optional[pd.DataFrame]) -> list:
    """Return sorted slate dates found in DK Game Info as strings YYYY-MM-DD."""
    if dk is None or "Game Info" not in dk.columns:
        return []
    dates=set()
    for gi in dk["Game Info"].dropna().astype(str).unique():
        m=re.search(r'(\d{1,2})/(\d{1,2})/(\d{4})', gi)
        if m:
            mm,dd,yy=map(int,m.groups())
            dates.add(f"{yy:04d}-{mm:02d}-{dd:02d}")
    return sorted(dates)

def unordered_pair(a,b):
    a=norm_team(a); b=norm_team(b)
    if not a or not b or a=="NAN" or b=="NAN":
        return None
    return "|".join(sorted([a,b]))

def matchup_sets_from_sources(dk=None, roo=None, master=None):
    dk_pairs=set(); dk_matchups=[]
    if dk is not None and "Game Info" in dk.columns:
        for gi in dk["Game Info"].dropna().astype(str).unique():
            away,home,matchup=parse_game_info(gi)
            pair=unordered_pair(away,home)
            if pair:
                dk_pairs.add(pair); dk_matchups.append(matchup)
    roo_pairs=set()
    if roo is not None:
        cols={c.lower():c for c in roo.columns}
        tc=cols.get("team") or cols.get("teamabbrev")
        oc=cols.get("opp") or cols.get("opponent")
        if tc and oc:
            for _,r in roo[[tc,oc]].dropna().drop_duplicates().iterrows():
                pair=unordered_pair(r[tc],r[oc])
                if pair: roo_pairs.add(pair)
    master_pairs=set()
    if master is not None:
        cols={c.lower():c for c in master.columns}
        tc=cols.get("team")
        oc=cols.get("opp") or cols.get("opponent")
        if tc and oc:
            for _,r in master[[tc,oc]].dropna().drop_duplicates().iterrows():
                pair=unordered_pair(r[tc],r[oc])
                if pair: master_pairs.add(pair)
    return dk_pairs, roo_pairs, master_pairs, sorted(set(dk_matchups))

def teams_from_portfolio_and_roo(pm: Optional[pd.DataFrame], roo: Optional[pd.DataFrame]) -> set:
    teams=set()
    if pm is not None and "Stack" in pm.columns:
        for x in pm["Stack"].dropna().astype(str).unique():
            t=team_from_stack(x)
            if t: teams.add(t)
    if pm is None or roo is None:
        return teams
    cols={c.lower():c for c in roo.columns}
    pc=cols.get("player") or cols.get("name") or cols.get("player name") or cols.get("player_names")
    tc=cols.get("team") or cols.get("teamabbrev")
    if not pc or not tc:
        return teams
    name_to_team={str(r[pc]).strip().upper():norm_team(r[tc]) for _,r in roo[[pc,tc]].dropna().iterrows()}
    slot_cols=[c for c in pm.columns if str(c).upper() in ["SP1","SP2","P","C","1B","2B","3B","SS","OF1","OF2","OF3","UTIL"]]
    for c in slot_cols:
        for raw in pm[c].dropna().astype(str).head(200):
            name=re.sub(r'\s*\([^)]*\)\s*$', '', raw).strip().upper()
            if name in name_to_team:
                teams.add(name_to_team[name])
    return teams

def validate_dk_slate(dk: Optional[pd.DataFrame], pm: Optional[pd.DataFrame], roo: Optional[pd.DataFrame], master: Optional[pd.DataFrame], selected_slate_date=None):
    dk_pairs, roo_pairs, master_pairs, dk_matchups = matchup_sets_from_sources(dk, roo, master)
    source_pairs = roo_pairs or master_pairs
    dates = extract_game_dates_from_dk(dk)
    warnings=[]; valid=True
    if not dk_pairs:
        return {"valid":False,"warnings":["No valid DK Game Info matchups found. Weather/ballpark mapping skipped."],"dk_matchups":[],"dk_dates":dates,"overlap":0,"source_count":len(source_pairs)}
    if selected_slate_date and dates and str(selected_slate_date) not in dates:
        valid=False
        warnings.append(f"DK Salaries date mismatch: selected slate date is {selected_slate_date}, but DK file contains {', '.join(dates)}.")
    if source_pairs:
        overlap=len(dk_pairs & source_pairs)
        needed=max(1, min(len(dk_pairs), len(source_pairs)))
        # If almost none of the DK games match ROO/Master, this is very likely the wrong salary slate.
        if overlap == 0 or overlap / needed < 0.35:
            valid=False
            warnings.append(f"DK Salaries matchup mismatch: only {overlap}/{needed} matchups overlap with ROO/Master sheets.")
    else:
        overlap=0
    portfolio_teams=teams_from_portfolio_and_roo(pm, roo)
    if portfolio_teams:
        dk_teams=set()
        for p0 in dk_pairs:
            dk_teams.update(p0.split('|'))
        missing=sorted(t for t in portfolio_teams if t and t not in dk_teams)
        if len(missing)>=2:
            valid=False
            warnings.append("Played/portfolio teams missing from DK salary slate: " + ", ".join(missing[:10]) + ("..." if len(missing)>10 else ""))
    return {"valid":valid,"warnings":warnings,"dk_matchups":dk_matchups,"dk_dates":dates,"overlap":overlap,"source_count":len(source_pairs)}

@st.cache_data(show_spinner=False)
def build_game_map(dk: Optional[pd.DataFrame]) -> pd.DataFrame:
    if dk is None or "Game Info" not in dk.columns: return pd.DataFrame()
    rows=[]
    for gi in dk["Game Info"].dropna().unique():
        away,home,matchup=parse_game_info(gi)
        if home:
            park,city,lat,lon,roof=TEAM_PARKS.get(home,("Unknown","Unknown",np.nan,np.nan,False))
            rows.append({"Matchup":matchup,"Away":away,"Home":home,"Game Info":gi,"Ballpark":park,"City":city,"Lat":lat,"Lon":lon,"Roof/Potential Roof":roof})
    return pd.DataFrame(rows).drop_duplicates("Matchup").sort_values("Matchup") if rows else pd.DataFrame()

@st.cache_data(ttl=900, show_spinner=False)
def fetch_weather(lat: float, lon: float) -> dict:
    if pd.isna(lat) or pd.isna(lon): return {}
    url="https://api.open-meteo.com/v1/forecast"
    params={"latitude":lat,"longitude":lon,"hourly":"temperature_2m,precipitation_probability,wind_speed_10m,wind_gusts_10m","forecast_days":2,"temperature_unit":"fahrenheit","wind_speed_unit":"mph","timezone":"auto"}
    try:
        r=requests.get(url, params=params, timeout=8); r.raise_for_status(); return r.json()
    except Exception: return {}

@st.cache_data(ttl=900, show_spinner=False)
def summarize_weather(game_map: pd.DataFrame, manual_weather: Optional[pd.DataFrame], auto_fetch: bool) -> pd.DataFrame:
    if game_map.empty: return pd.DataFrame()
    rows=[]
    manual = clean_cols(manual_weather) if manual_weather is not None else None
    for _,g in game_map.iterrows():
        temp=72; wind=5; rain=0; source="API off / default"
        if manual is not None and not manual.empty:
            cols={c.lower():c for c in manual.columns}
            team_col=next((cols[c] for c in cols if c in ["team","home","home team","teamabbrev"]), None)
            match_col=next((cols[c] for c in cols if c in ["matchup","game","game info"]), None)
            sub=manual.iloc[0:0]
            if team_col: sub=manual[manual[team_col].astype(str).str.upper().map(norm_team).eq(g.Home)]
            if sub.empty and match_col: sub=manual[manual[match_col].astype(str).str.upper().str.contains(str(g.Away),na=False)&manual[match_col].astype(str).str.upper().str.contains(str(g.Home),na=False)]
            if not sub.empty:
                row=sub.iloc[0]
                def pick(names, default):
                    for n in names:
                        for c in manual.columns:
                            if n in c.lower():
                                val=pd.to_numeric(row[c], errors="coerce")
                                if pd.notna(val): return float(val)
                    return default
                temp=pick(["temp","temperature"],temp); wind=pick(["wind speed","wind"],wind); rain=pick(["precip","rain","delay"],rain); source="uploaded weather"
        elif auto_fetch:
            data=fetch_weather(float(g.Lat), float(g.Lon))
            hr=data.get("hourly",{}) if data else {}
            if hr and hr.get("temperature_2m"):
                # use max rain/wind and avg temp over next 12 forecast points as a slate approximation
                temp=float(np.nanmean(hr.get("temperature_2m",[])[:12] or [72])); wind=float(np.nanmax(hr.get("wind_speed_10m",[])[:12] or [5])); rain=float(np.nanmax(hr.get("precipitation_probability",[])[:12] or [0])); source="Open-Meteo API next 12h"
        roof=bool(g["Roof/Potential Roof"])
        raw_risk = rain*.65 + max(wind-12,0)*2.0 + (8 if wind>=18 else 0)
        if roof: raw_risk *= .25
        risk=float(np.clip(raw_risk,0,100))
        label="🟢 Low"
        if risk>=55: label="🔴 High"
        elif risk>=25: label="🟡 Moderate"
        hitter_boost=np.clip((temp-70)*.45 + max(wind-10,0)*.7 - risk*.15, -20, 20)
        rows.append({"Matchup":g.Matchup,"Away":g.Away,"Home":g.Home,"Teams":f"{g.Away}, {g.Home}","Ballpark":g.Ballpark,"City":g.City,"Roof/Potential Roof":roof,"Temp °F":round(temp,1),"Wind mph":round(wind,1),"Rain/Delay %":round(rain,1),"Weather Risk":round(risk,1),"Risk Label":label,"Hitter Weather Boost":round(hitter_boost,1),"Weather Source":source})
    return pd.DataFrame(rows)

def team_from_stack(stack: str) -> Optional[str]:
    s=str(stack).upper().strip()
    # Portfolio Manager Stack often starts with team abbrev; find any known team token.
    for token in re.split(r'[^A-Z]+', s):
        t=norm_team(token)
        if t in TEAM_PARKS: return t
    if len(s)>=2:
        t=norm_team(s[:3]);
        if t in TEAM_PARKS: return t
    return None

def park_score_table(park_df: Optional[pd.DataFrame]) -> Dict[str,float]:
    if park_df is None: return {}
    p=clean_cols(park_df)
    name_col=next((c for c in p.columns if c.lower() in ["names","name","ballpark","park"]),None)
    if not name_col: return {}
    nums=[]
    for c in p.columns:
        if c!=name_col:
            vals=pd.to_numeric(p[c], errors="coerce")
            if vals.notna().sum()>0: p[c]=vals; nums.append(c)
    if not nums: return {}
    p["_park_score"] = p[nums].mean(axis=1).rank(pct=True)*100
    return dict(zip(p[name_col].astype(str), p["_park_score"].round(1)))

def team_metric_scores(df: Optional[pd.DataFrame], team_col_candidates=("Team","team")) -> Dict[str,float]:
    if df is None: return {}
    t=clean_cols(df)
    # If the sheet has dates, only use the most recent 14 days of that sheet.
    # This prevents stale March rows from carrying the slate when fresher hitter/pitcher logs are uploaded.
    if "Date" in t.columns:
        dates=pd.to_datetime(t["Date"], errors="coerce")
        if dates.notna().any():
            mx=dates.max()
            t=t.loc[dates.ge(mx-pd.Timedelta(days=14))].copy()
    team_col=next((c for c in t.columns if c.lower() in [x.lower() for x in team_col_candidates]), None)
    if not team_col: return {}
    t[team_col]=t[team_col].map(norm_team)
    good_keys=["xwoba","iso","hard","barrel","homer","avg score","trending","8+","runs","score"]
    bad_keys=["strikeout","k%"]
    components=[]
    for c in t.columns:
        if c==team_col: continue
        vals=pd.to_numeric(t[c], errors="coerce")
        if vals.notna().sum()==0: continue
        lc=c.lower()
        if any(k in lc for k in good_keys): components.append(pct_rank(vals, True))
        elif any(k in lc for k in bad_keys): components.append(pct_rank(vals, False))
    if not components: return {}
    t["_score"]=pd.concat(components, axis=1).mean(axis=1)
    return t.groupby(team_col)["_score"].mean().round(1).to_dict()

def sheet_max_date(df: Optional[pd.DataFrame]) -> str:
    if df is None or "Date" not in df.columns: return ""
    d=pd.to_datetime(df["Date"], errors="coerce")
    if not d.notna().any(): return ""
    return str(d.max().date())

def player_gamelog_scores(df: Optional[pd.DataFrame], mode: str="hitter") -> Dict[str,float]:
    """Return recent per-player trend scores from hitter/pitcher gamelog sheets."""
    if df is None: return {}
    t=clean_cols(df)
    if "Names" not in t.columns: return {}
    if "Date" in t.columns:
        dates=pd.to_datetime(t["Date"], errors="coerce")
        if dates.notna().any():
            mx=dates.max()
            t=t.loc[dates.ge(mx-pd.Timedelta(days=14))].copy()
    components=[]
    if mode == "pitcher":
        good_cols=["Strikeoutper","Strikeouts","Whiffs","Swings/Pitch","HWSr"]
        bad_cols=["xwOBA","xSLG","ISO","Hardper","HardperSwing","Barrels","Homeruns","Walkper","xBA","wOBA","AVG"]
    else:
        good_cols=["xwOBA","xSLG","ISO","Hardper","HardperSwing","Barrels","Homeruns","Walkper","AVG","xBA","Hits"]
        bad_cols=["Strikeoutper","Strikeouts"]
    lower_map={c.lower():c for c in t.columns}
    for c in good_cols:
        real=lower_map.get(c.lower())
        if real:
            vals=pd.to_numeric(t[real], errors="coerce")
            if vals.notna().sum()>0: components.append(pct_rank(vals, True))
    for c in bad_cols:
        real=lower_map.get(c.lower())
        if real:
            vals=pd.to_numeric(t[real], errors="coerce")
            if vals.notna().sum()>0: components.append(pct_rank(vals, False))
    if not components: return {}
    t["_player_log_score"]=pd.concat(components, axis=1).mean(axis=1).fillna(50)
    return t.groupby("Names")["_player_log_score"].mean().round(1).to_dict()

@st.cache_data(show_spinner=False)
def add_mlb_context(portfolio: pd.DataFrame, game_map: pd.DataFrame, weather: pd.DataFrame, park_df, team_df, scoring_df, master_df):
    out=portfolio.copy()
    out["Primary Stack Team"] = out["Stack"].map(team_from_stack) if "Stack" in out.columns else None
    # If Stack missing, try most common roster team via DKSalaries is too expensive; keep Unknown.
    team_to_game={}
    for _,g in game_map.iterrows():
        team_to_game[g.Away]=g.to_dict(); team_to_game[g.Home]=g.to_dict()
    for col in ["Matchup","Ballpark","Home/Away","Weather Label"]:
        out[col] = "Unknown"
    for col in ["Weather Risk","Weather Boost","Weather Score","Park Score","Team/Master Trend Score","MLB Stack Score"]:
        out[col] = 0.0
    park_scores=park_score_table(park_df); team_scores=team_metric_scores(team_df); scoring_scores=team_metric_scores(scoring_df); master_scores=team_metric_scores(master_df, ("Team",))
    stack_scores=[]; park_s=[]; trend_s=[]; weather_s=[]
    for i,row in out.iterrows():
        tm=row.get("Primary Stack Team")
        gm=team_to_game.get(tm,{})
        if gm:
            out.at[i,"Matchup"]=gm.get("Matchup","Unknown"); out.at[i,"Ballpark"]=gm.get("Ballpark","Unknown"); out.at[i,"Home/Away"]="Home" if tm==gm.get("Home") else "Away"
        wrow=weather[weather["Matchup"].eq(out.at[i,"Matchup"])] if not weather.empty else pd.DataFrame()
        wrisk=float(wrow["Weather Risk"].iloc[0]) if not wrow.empty else 0.0
        wboost=float(wrow["Hitter Weather Boost"].iloc[0]) if not wrow.empty else 0.0
        out.at[i,"Weather Risk"]=round(wrisk,1); out.at[i,"Weather Label"]=(wrow["Risk Label"].iloc[0] if not wrow.empty else "Unknown"); out.at[i,"Weather Boost"]=round(wboost,1)
        ps=park_scores.get(out.at[i,"Ballpark"],50); ts=np.nanmean([team_scores.get(tm,50), scoring_scores.get(tm,50), master_scores.get(tm,50)])
        ws=np.clip(100-wrisk+wboost,0,100)
        park_s.append(ps); trend_s.append(ts); weather_s.append(ws)
        base=np.nanmean([row.get("CKK",50), row.get("FPE",50), ps, ts, ws])
        stack_scores.append(round(float(base),2))
    out["Park Score"]=park_s; out["Team/Master Trend Score"]=np.round(trend_s,1); out["Weather Score"]=np.round(weather_s,1); out["MLB Stack Score"]=stack_scores
    out["MLB CKK"]=(.80*out["CKK"]+.12*out["MLB Stack Score"]+.08*out["Weather Score"]).round(2).clip(0,100)
    return out


def grade_from_score(x):
    try: x=float(x)
    except Exception: return "N/A"
    # MLB/DFS-friendly grading: 70+ is playable, 80+ is very strong, 90+ is core/elite.
    if x>=90: return "A+"
    if x>=85: return "A"
    if x>=80: return "A-"
    if x>=75: return "B+"
    if x>=70: return "B"
    if x>=65: return "B-"
    if x>=60: return "C+"
    if x>=55: return "C"
    if x>=45: return "D"
    return "F"

def status_from_score(x, hot_label="Hot", cold_label="Cold"):
    try: x=float(x)
    except Exception: return "Unknown"
    if x>=80: return "🔥 " + hot_label
    if x<=45: return "❄️ " + cold_label
    return "⚪ Neutral"

def find_col(df, options):
    if df is None: return None
    cols={str(c).lower().strip():c for c in df.columns}
    for o in options:
        if o.lower() in cols: return cols[o.lower()]
    for c in df.columns:
        lc=str(c).lower()
        if any(o.lower() in lc for o in options): return c
    return None

def normalize_player_df(roo):
    if roo is None: return pd.DataFrame()
    r=clean_cols(roo).copy()
    ren={}
    player=find_col(r,["player_names","player","name","player name"])
    pos=find_col(r,["position","pos"])
    teamc=find_col(r,["team","teamabbrev"])
    salary=find_col(r,["salary"])
    median=find_col(r,["median","projection","proj","fpts"])
    ceiling=find_col(r,["ceiling","ceil"])
    own=find_col(r,["ownership","own","large own","small own"])
    order=find_col(r,["order","batting order","lineup"])
    for old,new in [(player,"Player"),(pos,"Position"),(teamc,"Team"),(salary,"Salary"),(median,"Median"),(ceiling,"Ceiling"),(own,"Ownership"),(order,"Order")]:
        if old: ren[old]=new
    r=r.rename(columns=ren)
    for c in ["Player","Position","Team","Salary","Median","Ceiling","Ownership","Order"]:
        if c not in r.columns: r[c]=np.nan
    r["Team"]=r["Team"].map(norm_team)
    r["Position"]=r["Position"].astype(str).str.upper()
    for c in ["Salary","Median","Ceiling","Ownership","Order"]: r[c]=pd.to_numeric(r[c], errors="coerce")
    return r

@st.cache_data(show_spinner=False)
def make_hitter_trends(roo, game_map, weather, team_df, scoring_df, master_df, hitter_logs=None):
    p=normalize_player_df(roo)
    if p.empty: return pd.DataFrame()
    hitters=p[~p["Position"].str.contains("P", na=False)].copy()
    if hitters.empty: return hitters
    team_scores=team_metric_scores(team_df); scoring_scores=team_metric_scores(scoring_df); master_scores=team_metric_scores(master_df,("Team",))
    team_to_weather={}
    if not weather.empty:
        for _,w in weather.iterrows():
            for t in [w.get("Away"), w.get("Home")]: team_to_weather[t]=w.to_dict()
    hitters["Proj Score"]=pct_rank(hitters["Median"], True)
    hitters["Ceiling Score"]=pct_rank(hitters["Ceiling"], True)
    hitters["Value Score"]=pct_rank(hitters["Median"]/(hitters["Salary"].replace(0,np.nan)/1000), True)
    hitters["Own Fit"]=weighted_own_fit(hitters["Ownership"])
    hitters["Team Trend"]=[np.nanmean([team_scores.get(t,50), scoring_scores.get(t,50), master_scores.get(t,50)]) for t in hitters["Team"]]
    hitter_log_scores=player_gamelog_scores(hitter_logs, "hitter")
    hitters["Recent Hitter Log Score"]=hitters["Player"].map(hitter_log_scores).fillna(50)
    hitters["Weather Boost"]=[team_to_weather.get(t,{}).get("Hitter Weather Boost",0) for t in hitters["Team"]]
    hitters["Hitter Trend Score"]=(.20*hitters["Proj Score"]+.18*hitters["Ceiling Score"]+.14*hitters["Value Score"]+.12*hitters["Own Fit"]+.14*hitters["Team Trend"]+.14*hitters["Recent Hitter Log Score"]+.08*(50+hitters["Weather Boost"].fillna(0))).round(1).clip(0,100)
    hitters["Hitter Trend Grade"]=hitters["Hitter Trend Score"].map(grade_from_score)
    hitters["Ceiling Rating"]=hitters["Ceiling Score"].map(grade_from_score)
    hitters["Value Rating"]=hitters["Value Score"].map(grade_from_score)
    hitters["Boom Probability"]=(.55*hitters["Hitter Trend Score"]+.45*hitters["Ceiling Score"]).round(1).clip(0,100)
    hitters["Why Today"]=("Trend " + hitters["Hitter Trend Grade"].astype(str) + "; recent log " + hitters["Recent Hitter Log Score"].round(1).astype(str) + "; ceiling " + hitters["Ceiling Rating"].astype(str) + "; value " + hitters["Value Rating"].astype(str) + "; team/weather context included")
    return hitters.sort_values("Hitter Trend Score", ascending=False)

@st.cache_data(show_spinner=False)
def make_pitcher_trends(roo, game_map, weather, team_df, scoring_df, master_df, pitcher_logs=None):
    p=normalize_player_df(roo)
    if p.empty: return pd.DataFrame()
    pit=p[p["Position"].str.contains("P", na=False)].copy()
    if pit.empty: return pit
    pit["Proj Score"]=pct_rank(pit["Median"], True)
    pit["Ceiling Score"]=pct_rank(pit["Ceiling"], True)
    pit["Value Score"]=pct_rank(pit["Median"]/(pit["Salary"].replace(0,np.nan)/1000), True)
    # Pitcher ownership fit rewards strong pitchers but slightly avoids extreme chalk.
    pit["Own Fit"]=weighted_own_fit(pit["Ownership"])
    pitcher_log_scores=player_gamelog_scores(pitcher_logs, "pitcher")
    pit["Recent Pitcher Log Score"]=pit["Player"].map(pitcher_log_scores).fillna(50)
    pit["Pitcher Trend Score"]=(.27*pit["Ceiling Score"]+.25*pit["Proj Score"]+.15*pit["Value Score"]+.13*pit["Own Fit"]+.20*pit["Recent Pitcher Log Score"]).round(1).clip(0,100)
    pit["Pitcher Trend Grade"]=pit["Pitcher Trend Score"].map(grade_from_score)
    pit["Hot/Neutral/Cold"]=pit["Pitcher Trend Score"].map(lambda x: status_from_score(x,"Hot","Cold"))
    pit["Risk Meter"]=(100-(.55*pit["Pitcher Trend Score"]+.45*pit["Own Fit"])).round(1).clip(0,100)
    pit["Ceiling Meter"]=pit["Ceiling Score"].round(1)
    pit["Bust Probability"]=(100-(.45*pit["Pitcher Trend Score"]+.35*pit["Proj Score"]+.20*pit["Value Score"])).round(1).clip(0,100)
    pit["Why Today"]=("Pitcher trend " + pit["Pitcher Trend Grade"].astype(str) + "; recent log " + pit["Recent Pitcher Log Score"].round(1).astype(str) + "; ceiling meter " + pit["Ceiling Meter"].astype(str) + "; ownership/value adjusted")
    return pit.sort_values("Pitcher Trend Score", ascending=False)


MLB_TEAM_NAMES = {
    "ARI":["ARIZONA DIAMONDBACKS","DIAMONDBACKS"],"ATL":["ATLANTA BRAVES","BRAVES"],"BAL":["BALTIMORE ORIOLES","ORIOLES"],"BOS":["BOSTON RED SOX","RED SOX"],
    "CHC":["CHICAGO CUBS","CUBS"],"CWS":["CHICAGO WHITE SOX","WHITE SOX"],"CIN":["CINCINNATI REDS","REDS"],"CLE":["CLEVELAND GUARDIANS","GUARDIANS"],
    "COL":["COLORADO ROCKIES","ROCKIES"],"DET":["DETROIT TIGERS","TIGERS"],"HOU":["HOUSTON ASTROS","ASTROS"],"KC":["KANSAS CITY ROYALS","ROYALS"],
    "LAA":["LOS ANGELES ANGELS","ANGELS"],"LAD":["LOS ANGELES DODGERS","DODGERS"],"MIA":["MIAMI MARLINS","MARLINS"],"MIL":["MILWAUKEE BREWERS","BREWERS"],
    "MIN":["MINNESOTA TWINS","TWINS"],"NYM":["NEW YORK METS","METS"],"NYY":["NEW YORK YANKEES","YANKEES"],"OAK":["ATHLETICS","OAKLAND ATHLETICS","A'S"],
    "PHI":["PHILADELPHIA PHILLIES","PHILLIES"],"PIT":["PITTSBURGH PIRATES","PIRATES"],"SD":["SAN DIEGO PADRES","PADRES"],"SF":["SAN FRANCISCO GIANTS","GIANTS"],
    "SEA":["SEATTLE MARINERS","MARINERS"],"STL":["ST. LOUIS CARDINALS","ST LOUIS CARDINALS","CARDINALS"],"TB":["TAMPA BAY RAYS","RAYS"],
    "TEX":["TEXAS RANGERS","RANGERS"],"TOR":["TORONTO BLUE JAYS","BLUE JAYS"],"WSH":["WASHINGTON NATIONALS","NATIONALS"]
}

def american_to_prob(odds):
    try: odds=float(odds)
    except Exception: return np.nan
    if odds < 0: return abs(odds)/(abs(odds)+100)
    return 100/(odds+100)

def estimate_implied_runs(total, team_prob):
    # Lightweight approximation: total split based on win probability.
    try:
        total=float(total); team_prob=float(team_prob)
    except Exception:
        return np.nan
    adj=(team_prob-.50)*1.6
    return max(0, total/2 + adj)

@st.cache_data(ttl=900, show_spinner=False)
def fetch_oddsapi_mlb(api_key: str):
    """Return (events, status_message). Uses The Odds API current MLB odds.
    If the key is missing/invalid or the request fails, the app will mark Vegas as Not Connected
    instead of pretending neutral 50s are real Vegas scores.
    """
    if not api_key:
        return [], "No API key entered"
    url="https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"
    params={"apiKey":api_key,"regions":"us","markets":"h2h,totals","oddsFormat":"american"}
    try:
        r=requests.get(url, params=params, timeout=12)
        if r.status_code != 200:
            return [], f"Odds API error {r.status_code}: {r.text[:160]}"
        data=r.json()
        return data, f"Connected: {len(data)} MLB odds events returned"
    except Exception as e:
        return [], f"Odds API request failed: {e}"

def team_name_match(name: str) -> Optional[str]:
    n=str(name).upper().replace(".","").strip()
    for abbr,names in MLB_TEAM_NAMES.items():
        if any(x.replace(".","") in n or n in x.replace(".","") for x in names):
            return abbr
    return None

@st.cache_data(ttl=900, show_spinner=False)
def build_vegas_table(game_map: pd.DataFrame, api_key: str = "") -> pd.DataFrame:
    if game_map is None or game_map.empty:
        return pd.DataFrame()
    odds, status = fetch_oddsapi_mlb(api_key)
    rows=[]
    # IMPORTANT: no fake 50s as real Vegas. Missing odds are clearly Not Connected and excluded from Stack Score weights.
    for _,g in game_map.iterrows():
        rows.append({"Matchup":g.Matchup,"Away":g.Away,"Home":g.Home,"Game Total":np.nan,"Away ML":np.nan,"Home ML":np.nan,"Away ITT":np.nan,"Home ITT":np.nan,"Vegas Score Away":np.nan,"Vegas Score Home":np.nan,"Vegas Connected":False,"Vegas Source":status})
    if not odds:
        return pd.DataFrame(rows)
    out=pd.DataFrame(rows)
    for ev in odds:
        home=team_name_match(ev.get("home_team","")); away=team_name_match(ev.get("away_team",""))
        if not home or not away: continue
        matchup=f"{away} @ {home}"
        if matchup not in set(out["Matchup"]): continue
        home_ml=away_ml=total=np.nan
        for book in ev.get("bookmakers",[])[:3]:
            for m in book.get("markets",[]):
                if m.get("key")=="h2h":
                    for o in m.get("outcomes",[]):
                        t=team_name_match(o.get("name",""));
                        if t==home and pd.isna(home_ml): home_ml=o.get("price",np.nan)
                        if t==away and pd.isna(away_ml): away_ml=o.get("price",np.nan)
                if m.get("key")=="totals" and pd.isna(total):
                    outs=m.get("outcomes",[])
                    if outs: total=outs[0].get("point",np.nan)
        hp=american_to_prob(home_ml); ap=american_to_prob(away_ml)
        home_itt=estimate_implied_runs(total,hp); away_itt=estimate_implied_runs(total,ap)
        home_score=np.clip(50 + (home_itt-4.2)*12 if pd.notna(home_itt) else 50,0,100)
        away_score=np.clip(50 + (away_itt-4.2)*12 if pd.notna(away_itt) else 50,0,100)
        idx=out.index[out["Matchup"].eq(matchup)]
        if len(idx):
            i=idx[0]
            out.loc[i,["Game Total","Away ML","Home ML","Away ITT","Home ITT","Vegas Score Away","Vegas Score Home","Vegas Connected","Vegas Source"]]=[total,away_ml,home_ml,away_itt,home_itt,away_score,home_score,True,"The Odds API current odds"]
    return out.round({"Game Total":1,"Away ITT":2,"Home ITT":2,"Vegas Score Away":1,"Vegas Score Home":1})

def bankroll_from_slate(score, risk_pref="Balanced"):
    try: score=float(score)
    except Exception: return 2.0
    if score>=90: pct=9.0
    elif score>=80: pct=6.5
    elif score>=70: pct=4.0
    elif score>=60: pct=2.5
    else: pct=1.5
    if risk_pref=="Conservative": pct*=0.65
    elif risk_pref=="Aggressive": pct*=1.25
    return round(float(np.clip(pct,1,10)),1)

def calculate_slate_rating(num_games, weather, stack_trends, scored, risk_pref="Balanced", vegas=None):
    games_score=np.clip(45 + min(float(num_games or 0),15)*3.5, 35, 100)
    weather_score=85.0
    if weather is not None and not weather.empty and "Weather Risk" in weather.columns:
        avg_risk=pd.to_numeric(weather["Weather Risk"], errors="coerce").fillna(0).mean()
        high_games=(pd.to_numeric(weather["Weather Risk"], errors="coerce").fillna(0)>=55).sum()
        weather_score=np.clip(100-avg_risk-high_games*8,0,100)
    stack_depth=60.0
    if stack_trends is not None and not stack_trends.empty:
        st_scores=pd.to_numeric(stack_trends["Stack Trend Score"], errors="coerce").fillna(50)
        playable=(st_scores>=75).sum()
        elite=(st_scores>=90).sum()
        stack_depth=np.clip(45 + playable*6 + elite*5, 0, 100)
    portfolio_score=float(pd.to_numeric(scored.get("PBI",pd.Series([60])), errors="coerce").fillna(60).mean()) if scored is not None and not scored.empty else 60
    dup_score=70.0
    if scored is not None and "Dupes" in scored.columns:
        dup_score=float(dupe_score(scored["Dupes"]).mean())
    vegas_score=65.0
    if vegas is not None and not vegas.empty and "Vegas Connected" in vegas.columns and vegas["Vegas Connected"].fillna(False).any():
        totals=pd.to_numeric(vegas.get("Game Total"), errors="coerce")
        itt=pd.concat([pd.to_numeric(vegas.get("Away ITT"), errors="coerce"), pd.to_numeric(vegas.get("Home ITT"), errors="coerce")], ignore_index=True)
        high_totals=(totals>=9).sum() if totals.notna().any() else 0
        high_itts=(itt>=4.8).sum() if itt.notna().any() else 0
        vegas_score=float(np.clip(55 + high_totals*5 + high_itts*2.5, 40, 100))
        slate_score=np.clip(.22*games_score+.20*weather_score+.23*stack_depth+.13*portfolio_score+.08*dup_score+.14*vegas_score,0,100)
    else:
        slate_score=np.clip(.25*games_score+.25*weather_score+.25*stack_depth+.15*portfolio_score+.10*dup_score,0,100)
    br=bankroll_from_slate(slate_score, risk_pref)
    if slate_score>=90: label="🟢 Attack slate"
    elif slate_score>=80: label="🟢 Strong slate"
    elif slate_score>=70: label="🟡 Normal slate"
    elif slate_score>=60: label="🟠 Caution slate"
    else: label="🔴 Thin / volatile slate"
    reasons=[f"{num_games} games", f"Weather score {weather_score:.1f}", f"Stack depth {stack_depth:.1f}", f"Portfolio PBI {portfolio_score:.1f}", f"Duplication health {dup_score:.1f}", f"Vegas score {vegas_score:.1f}" if vegas is not None and not vegas.empty and "Vegas Connected" in vegas.columns and vegas["Vegas Connected"].fillna(False).any() else "Vegas not connected"]
    return {"Slate Rating":round(float(slate_score),1),"Slate Label":label,"Recommended BR %":br,"Reasons":"; ".join(reasons),"Games Score":round(float(games_score),1),"Weather Score":round(float(weather_score),1),"Vegas Score":round(float(vegas_score),1),"Stack Depth Score":round(float(stack_depth),1),"Portfolio Score":round(float(portfolio_score),1),"Duplication Score":round(float(dup_score),1)}



def normalize_pct_value(series):
    """Return percentages on a 0-100 scale, accepting either 0.43 or 43 style inputs."""
    x = pd.to_numeric(series, errors="coerce")
    if x.dropna().empty:
        return pd.Series(np.nan, index=series.index)
    # PayDirt scoring CSVs export 43% as 0.43 for some cols, but ownership as 73.98.
    if x.max(skipna=True) <= 1.5:
        x = x * 100
    return x

@st.cache_data(show_spinner=False)
def make_upside_stacks(scoring_df):
    """James-style upside stack table from PayDirt Scoring Percentages.

    Uses 8+ Runs as the main pool filter, then layers Top Score, Avg Score,
    Win %, and ownership leverage to find upside that is not just chalk.
    """
    if scoring_df is None or scoring_df.empty:
        return pd.DataFrame()
    df = clean_cols(scoring_df)
    cols = {c.lower(): c for c in df.columns}
    team_col = next((cols[c] for c in ["names", "team"] if c in cols), None)
    if team_col is None:
        return pd.DataFrame()
    out = pd.DataFrame()
    out["Team"] = df[team_col].astype(str).str.upper().str.strip()
    def get_col(*names):
        for n in names:
            if n.lower() in cols:
                return cols[n.lower()]
        return None
    avg_col = get_col("avgScore", "avg score")
    eight_col = get_col("eightPlusRuns", "8+ Runs", "8+ Runs %", "eight_plus_runs")
    top_col = get_col("topScore", "DK Main Top Score", "DK Main Top Score %", "top score")
    own_col = get_col("teamOwnPct", "Team Own%", "Team Own %", "team ownership")
    win_col = get_col("winPercentage", "Win %", "winPercentage")
    first_col = get_col("avgFirstInning", "Avg 1st", "avg first inning")
    fifth_col = get_col("avgFifthInning", "Avg 5th", "avg fifth inning")
    opp_col = get_col("oppSP", "Opp SP", "opposing pitcher")
    prio_col = get_col("prio", "priority")
    out["Opp SP"] = df[opp_col].astype(str) if opp_col else ""
    out["Prio"] = df[prio_col].astype(str) if prio_col else ""
    out["Avg Score"] = pd.to_numeric(df[avg_col], errors="coerce") if avg_col else np.nan
    out["8+ Runs %"] = normalize_pct_value(df[eight_col]) if eight_col else np.nan
    out["Top Score %"] = normalize_pct_value(df[top_col]) if top_col else np.nan
    out["Team Own %"] = normalize_pct_value(df[own_col]) if own_col else np.nan
    out["Win %"] = normalize_pct_value(df[win_col]) if win_col else np.nan
    out["Avg 1st Inning"] = pd.to_numeric(df[first_col], errors="coerce") if first_col else np.nan
    out["Avg 5th Inning"] = pd.to_numeric(df[fifth_col], errors="coerce") if fifth_col else np.nan

    # Component scores. 8+ Runs and Top Score are already direct upside probabilities.
    avg_score = pct_rank(out["Avg Score"], True)
    eight_score = out["8+ Runs %"].fillna(out["8+ Runs %"].median()).clip(0, 100)
    top_score = out["Top Score %"].fillna(out["Top Score %"].median()).clip(0, 100)
    win_score = out["Win %"].fillna(out["Win %"].median()).clip(0, 100)
    own = out["Team Own %"].replace(0, np.nan)
    raw_leverage = ((out["8+ Runs %"].fillna(0) + out["Top Score %"].fillna(0)) / own).replace([np.inf, -np.inf], np.nan)
    leverage_score = pct_rank(raw_leverage, True)

    out["Upside Score"] = (0.35*eight_score + 0.25*top_score + 0.20*avg_score + 0.10*win_score + 0.10*leverage_score).round(1)
    out["Upside Leverage"] = raw_leverage.round(3)
    out["Leverage Score"] = leverage_score.round(1)
    out["James Pool"] = np.where(out["8+ Runs %"] >= 25, "✅ 25%+ 8 Run Pool", np.where(out["8+ Runs %"] >= 20, "🟠 Contrarian 20–24%", "❌ Below Pool"))
    out = out.sort_values(["Upside Score", "8+ Runs %", "Top Score %"], ascending=False).reset_index(drop=True)
    out["Upside Rank"] = np.arange(1, len(out)+1)
    pct = (1-(out["Upside Rank"]-1)/max(len(out)-1,1))*100
    out["Upside Grade"] = pd.Series(pct).map(lambda p: "A+" if p>=95 else "A" if p>=88 else "A-" if p>=80 else "B+" if p>=70 else "B" if p>=60 else "B-" if p>=50 else "C+" if p>=35 else "C" if p>=20 else "D" if p>=10 else "F").values
    def rec(row):
        if row["Upside Rank"] == 1: return "⭐ Drew Favorite Upside"
        if row["8+ Runs %"] >= 25 and row["Top Score %"] >= 5 and row["Upside Rank"] <= max(3, int(np.ceil(len(out)*0.25))): return "🔥 Core Upside"
        if row["8+ Runs %"] >= 25: return "🟢 James Pool Playable"
        if row["8+ Runs %"] >= 20: return "🟠 Contrarian Upside"
        return "🔴 Low Upside"
    out["Upside Recommendation"] = out.apply(rec, axis=1)
    out["Why Upside"] = out.apply(lambda r: f"8+ Runs {r['8+ Runs %']:.1f}%, Top Score {r['Top Score %']:.1f}%, Avg Score {r['Avg Score']:.2f}, Own {r['Team Own %']:.1f}%, leverage {r['Upside Leverage'] if pd.notna(r['Upside Leverage']) else 'NA'}", axis=1)
    return out

@st.cache_data(show_spinner=False)
def make_stack_trends(scored, weather, park_df, team_df, scoring_df, master_df, vegas_df=None):
    teams=sorted([t for t in set(scored.get("Primary Stack Team",pd.Series(dtype=str)).dropna()) if str(t)!="None"])
    rows=[]
    team_scores=team_metric_scores(team_df); scoring_scores=team_metric_scores(scoring_df); master_scores=team_metric_scores(master_df,("Team",))
    park_scores=park_score_table(park_df)
    for t in teams:
        sub=scored[scored.get("Primary Stack Team").eq(t)]
        matchup=sub["Matchup"].mode().iloc[0] if "Matchup" in sub and not sub["Matchup"].mode().empty else "Unknown"
        ballpark=sub["Ballpark"].mode().iloc[0] if "Ballpark" in sub and not sub["Ballpark"].mode().empty else "Unknown"
        wrow=weather[weather["Matchup"].eq(matchup)] if not weather.empty else pd.DataFrame()
        wrisk=float(wrow["Weather Risk"].iloc[0]) if not wrow.empty else 0
        wboost=float(wrow["Hitter Weather Boost"].iloc[0]) if not wrow.empty else 0
        trend=np.nanmean([team_scores.get(t,50), scoring_scores.get(t,50), master_scores.get(t,50)])
        park=park_scores.get(ballpark,50)
        own=100-pct_rank(pd.Series([len(sub)]), True).iloc[0] if len(scored)>0 else 50
        avg_ckk=float(sub["CKK"].mean()) if "CKK" in sub else 50
        avg_fpe=float(sub["FPE"].mean()) if "FPE" in sub else 50
        leverage=float(sub["Lineup Edge"].mean()) if "Lineup Edge" in sub else 0
        lev_score=np.clip(50+leverage*5,0,100)
        vegas_score=np.nan; itt=np.nan; vegas_connected=False
        if vegas_df is not None and not vegas_df.empty and matchup in set(vegas_df["Matchup"]):
            vrow=vegas_df[vegas_df["Matchup"].eq(matchup)].iloc[0]
            vegas_connected=bool(vrow.get("Vegas Connected", False))
            if t==vrow.get("Home"):
                vegas_score=pd.to_numeric(vrow.get("Vegas Score Home",np.nan), errors="coerce"); itt=vrow.get("Home ITT",np.nan)
            elif t==vrow.get("Away"):
                vegas_score=pd.to_numeric(vrow.get("Vegas Score Away",np.nan), errors="coerce"); itt=vrow.get("Away ITT",np.nan)
        base_parts=[(.20,trend),(.15,park),(.15,(100-wrisk+wboost)),(.17,avg_fpe),(.13,avg_ckk),(.10,lev_score)]
        conf_parts=[(.25,trend),(.20,park),(.20,(100-wrisk)),(.10,avg_ckk),(.10,lev_score)]
        if vegas_connected and pd.notna(vegas_score):
            base_parts.append((.10,float(vegas_score)))
            conf_parts.append((.15,float(vegas_score)))
        # Renormalize if Vegas is not connected so missing odds do not silently become 50.
        stack_score=np.clip(sum(w*v for w,v in base_parts)/sum(w for w,_ in base_parts),0,100)
        confidence=np.clip(sum(w*v for w,v in conf_parts)/sum(w for w,_ in conf_parts),0,100)
        rec="Core/Heavy" if stack_score>=90 and confidence>=80 else "Playable" if stack_score>=75 else "Contrarian only" if stack_score>=65 else "Fade"
        rows.append({"Team":t,"Lineups":len(sub),"Matchup":matchup,"Ballpark":ballpark,"Overall Stack Grade":grade_from_score(stack_score),"Stack Trend Score":round(stack_score,1),"Stack Confidence":round(confidence,1),"Stack Recommendation":rec,"Vegas Score":round(float(vegas_score),1) if pd.notna(vegas_score) else np.nan,"Vegas Connected":vegas_connected,"Implied Team Total":round(float(itt),2) if pd.notna(itt) else np.nan,"Boom Score":round(.55*stack_score+.45*avg_fpe,1),"Bust Risk":round(100-stack_score+wrisk*.20,1),"Leverage Grade":grade_from_score(lev_score),"Weather Risk":round(wrisk,1),"Park Score":round(park,1),"Team Trend":round(trend,1),"Why Today":f"Trend {round(trend,1)}, park {round(park,1)}, weather risk {round(wrisk,1)}, Vegas {round(float(vegas_score),1) if pd.notna(vegas_score) else 'Not connected'}, confidence {round(confidence,1)}, leverage grade {grade_from_score(lev_score)}"})
    if not rows:
        return pd.DataFrame()
    df=pd.DataFrame(rows).sort_values("Stack Trend Score", ascending=False).reset_index(drop=True)
    # Slate-relative ranking: every slate gets top/core/playable stack tiers even if raw scores are clustered.
    df["Stack Rank"]=np.arange(1, len(df)+1)
    pct=(1-(df["Stack Rank"]-1)/max(len(df)-1,1))*100
    df["Slate Percentile"]=pct.round(1)
    def rel_grade(p):
        if p>=95: return "A+"
        if p>=88: return "A"
        if p>=80: return "A-"
        if p>=70: return "B+"
        if p>=60: return "B"
        if p>=50: return "B-"
        if p>=35: return "C+"
        if p>=20: return "C"
        if p>=10: return "D"
        return "F"
    def rel_rec(rank, n, conf):
        if rank==1: return "⭐ Drew Favorite"
        frac=rank/max(n,1)
        if frac<=0.20: return "🔥 Core Stack"
        if frac<=0.40: return "🟢 Strong GPP"
        if frac<=0.65: return "🟡 Playable"
        if frac<=0.85: return "🟠 Contrarian"
        return "🔴 Fade"
    df["Overall Stack Grade"]=df["Slate Percentile"].map(rel_grade)
    df["Stack Recommendation"]=[rel_rec(r, len(df), c) for r,c in zip(df["Stack Rank"], df["Stack Confidence"])]
    return df

@st.cache_data(show_spinner=False)
def make_position_leverage(roo):
    p=normalize_player_df(roo)
    if p.empty: return pd.DataFrame()
    hitters=p[~p["Position"].str.contains("P", na=False)].copy()
    if hitters.empty: return hitters
    hitters["Projection Score"]=pct_rank(hitters["Median"], True)
    hitters["Ceiling Score"]=pct_rank(hitters["Ceiling"], True)
    hitters["Salary Score"]=pct_rank(hitters["Median"]/(hitters["Salary"].replace(0,np.nan)/1000), True)
    hitters["Ownership Leverage"]=(100-pct_rank(hitters["Ownership"], True)).clip(0,100)
    hitters["Trend Score"]=(.5*hitters["Projection Score"]+.5*hitters["Ceiling Score"]).round(1)
    hitters["Position Group"]=np.where(hitters["Position"].str.contains("OF",na=False),"OF",np.where(hitters["Position"].isin(["1B","2B","3B","SS","C"]),"IF","Other"))
    # IF/OF Priority: if the scoring sheet includes priority later, this can be merged; for now position-specific leverage is projection/ceiling/ownership/salary.
    hitters["Position Leverage Score"]=(.30*hitters["Ownership Leverage"]+.25*hitters["Ceiling Score"]+.20*hitters["Projection Score"]+.15*hitters["Salary Score"]+.10*hitters["Trend Score"]).round(1).clip(0,100)
    hitters["Leverage Tag"]=pd.cut(hitters["Position Leverage Score"], bins=[-1,45,65,80,101], labels=["Chalk Fade","Neutral","Good Leverage","Elite Leverage"])
    return hitters.sort_values("Position Leverage Score", ascending=False)

@st.cache_data(show_spinner=False)
def apply_trend_adjustments(scored, stack_trends):
    out=scored.copy()
    if stack_trends is None or stack_trends.empty or "Primary Stack Team" not in out.columns:
        out["CKK Trend Adj"]=out.get("MLB CKK",out["CKK"])
        out["FPE Trend Adj"]=out["FPE"]
        return out
    mp=dict(zip(stack_trends["Team"], stack_trends["Stack Trend Score"]))
    stack_score=out["Primary Stack Team"].map(mp).fillna(50)
    weather_score=out["Weather Score"] if "Weather Score" in out.columns else 50
    adjustment=((stack_score-50)*.08 + (pd.to_numeric(weather_score,errors="coerce").fillna(50)-50)*.04).clip(-8,8)
    out["Trend Adjustment"] = adjustment.round(2)
    out["CKK Trend Adj"]=(out.get("MLB CKK",out["CKK"])+adjustment).round(2).clip(0,100)
    out["FPE Trend Adj"]=(out["FPE"]+adjustment*.75).round(2).clip(0,100)
    return out

def slate_story(stack_trends, pitcher_trends, hitter_trends, weather):
    parts=[]
    if stack_trends is not None and not stack_trends.empty:
        top=stack_trends.iloc[0]
        parts.append(f"The slate currently favors {top['Team']} stacks: Stack Trend {top['Stack Trend Score']} ({top['Overall Stack Grade']}), matchup {top['Matchup']}, park {top['Park Score']}, weather risk {top['Weather Risk']}.")
    if pitcher_trends is not None and not pitcher_trends.empty:
        top=pit= pitcher_trends.iloc[0]
        parts.append(f"Top pitcher trend: {top['Player']} ({top.get('Team','')}) with a {top['Pitcher Trend Grade']} grade, ceiling meter {top['Ceiling Meter']}, bust probability {top['Bust Probability']}.")
    if hitter_trends is not None and not hitter_trends.empty:
        h=hitter_trends.iloc[0]
        parts.append(f"Top hitter trend/value: {h['Player']} ({h.get('Team','')}) with Hitter Trend {h['Hitter Trend Score']} and Boom Probability {h['Boom Probability']}.")
    if weather is not None and not weather.empty:
        risky=weather.sort_values("Weather Risk", ascending=False).head(1).iloc[0]
        if risky["Weather Risk"]>=25:
            parts.append(f"Weather watch: {risky['Matchup']} at {risky['Ballpark']} shows {risky['Risk Label']} risk ({risky['Weather Risk']}).")
        else:
            parts.append("Weather looks mostly manageable right now based on the ballpark API risk table.")
    if not parts: return "Upload MLB files to generate a slate story."
    return " ".join(parts)



# -----------------------------
# CKK Memory / Decision Journal
# -----------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "ckk_memory.db")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "ckk_config.json")

def load_config():
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        return True
    except Exception:
        return False

def init_memory_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            saved_at TEXT,
            slate_date TEXT,
            sport TEXT,
            slate_name TEXT,
            slate_type TEXT,
            slate_month TEXT,
            slate_day TEXT,
            slate_size INTEGER,
            contest_type TEXT,
            strategy TEXT,
            bankroll REAL,
            amount_played REAL,
            num_entries INTEGER,
            entry_fee REAL,
            bankroll_pct REAL,
            slate_rating REAL,
            slate_label TEXT,
            recommended_br_pct REAL,
            lineup_number INTEGER,
            lineup_json TEXT,
            metrics_json TEXT,
            result_entered INTEGER DEFAULT 0,
            winnings REAL,
            profit_loss REAL,
            cashed INTEGER,
            notes TEXT
        )
    """)
    # Lightweight migrations for users upgrading from older local databases.
    cur.execute("PRAGMA table_info(decisions)")
    existing_cols = {row[1] for row in cur.fetchall()}
    for col, ddl in {
        "num_entries": "ALTER TABLE decisions ADD COLUMN num_entries INTEGER DEFAULT 1",
        "entry_fee": "ALTER TABLE decisions ADD COLUMN entry_fee REAL DEFAULT 0",
        "log_text": "ALTER TABLE decisions ADD COLUMN log_text TEXT DEFAULT ''",
        "slate_type": "ALTER TABLE decisions ADD COLUMN slate_type TEXT DEFAULT 'Other'",
        "slate_month": "ALTER TABLE decisions ADD COLUMN slate_month TEXT DEFAULT ''",
        "slate_day": "ALTER TABLE decisions ADD COLUMN slate_day TEXT DEFAULT ''"
    }.items():
        if col not in existing_cols:
            cur.execute(ddl)
    con.commit(); con.close()


def json_safe(v):
    try:
        if pd.isna(v): return None
    except Exception:
        pass
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (pd.Timestamp, datetime)): return str(v)
    return v


def lineup_players(row):
    players = []
    for c in ROSTER_COLS:
        if c in row.index:
            val = row.get(c)
            if pd.notna(val) and str(val).strip() and str(val).strip().lower() != "nan":
                players.append({"slot": c, "player": str(val)})
    return players


def lineup_summary(row, max_players=10):
    players = lineup_players(row)
    if not players:
        return "No roster columns found"
    shown = players[:max_players]
    text = " | ".join([f"{p['slot']}: {p['player']}" for p in shown])
    if len(players) > max_players:
        text += f" | +{len(players)-max_players} more"
    return text


def add_lineup_display_columns(df):
    out = df.copy()
    roster_cols = [c for c in ROSTER_COLS if c in out.columns]
    if roster_cols:
        out["Lineup Players"] = out.apply(lineup_summary, axis=1)
        out["Roster Count"] = out[roster_cols].notna().sum(axis=1)
    elif "Lineup Players" not in out.columns:
        out["Lineup Players"] = "No roster columns found"
        out["Roster Count"] = 0
    return out

def lineup_matches_team(row, teams: list[str]) -> bool:
    if not teams:
        return True
    teams = [norm_team(t) for t in teams]
    vals = []
    for c in ["Primary Stack Team", "Stack", "Matchup", "Home/Away"] + ROSTER_COLS:
        if c in row.index and pd.notna(row.get(c)):
            vals.append(str(row.get(c)).upper())
    blob = " | ".join(vals)
    return any(t in blob for t in teams)


def render_lineup_cards(df, max_cards=25):
    if df.empty:
        st.info("No lineups match those filters.")
        return
    view = df.head(max_cards).copy()
    for _, row in view.iterrows():
        title = f"Lineup #{row.get('Lineup #','?')}"
        stack = row.get("Primary Stack Team", row.get("Stack", ""))
        matchup = row.get("Matchup", "")
        chips = []
        for label, col in [("CKK","CKK"),("FPE","FPE"),("Conf","Confidence"),("PBI","PBI"),("Stack","MLB Stack Score"),("Weather","Weather Risk")]:
            if col in row.index and pd.notna(row.get(col)):
                chips.append(f"<span class='metric-chip'><b>{label}</b>: {row.get(col)}</span>")
        players = lineup_players(row)
        player_html = "".join([f"<div class='player-line'><b>{p['slot']}</b>: {p['player']}</div>" for p in players]) or "<div class='player-line'>No roster columns found</div>"
        st.markdown(f"""
        <div class='lineup-card'>
          <div class='lineup-title'>{title} — {row.get('Decision','')}</div>
          <div><b>Stack:</b> {stack} &nbsp; <b>Matchup:</b> {matchup}</div>
          <div>{''.join(chips)}</div>
          {player_html}
        </div>
        """, unsafe_allow_html=True)
    if len(df) > max_cards:
        st.caption(f"Showing top {max_cards} of {len(df)} matching lineups. Use filters or table view for more.")


def save_decision_record(meta: dict, row: pd.Series, lineup_number: int):
    init_memory_db()
    metric_cols = ["CKK","FPE","Confidence","PBI","Print Probability","MLB CKK","CKK Trend Adj","FPE Trend Adj","MLB Stack Score","Primary Stack Team","Stack","Matchup","Ballpark","Weather Risk","Weather Label","Park Score","Team/Master Trend Score","Win%","Finish_percentile","Lineup Edge","Geomean","Diversity","Weighted Own","Dupes","median"]
    metrics = {c: json_safe(row.get(c)) for c in metric_cols if c in row.index}
    lineup = {"lineup_number": lineup_number, "players": lineup_players(row)}
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("""
        INSERT INTO decisions (
            saved_at, slate_date, sport, slate_name, slate_type, slate_month, slate_day, slate_size, contest_type, strategy,
            bankroll, amount_played, num_entries, entry_fee, bankroll_pct, slate_rating, slate_label, recommended_br_pct,
            lineup_number, lineup_json, metrics_json, notes, log_text
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        datetime.now().isoformat(timespec="seconds"),
        str(meta.get("slate_date")), meta.get("sport"), meta.get("slate_name"), meta.get("slate_type"), meta.get("slate_month"), meta.get("slate_day"), int(meta.get("slate_size") or 0),
        meta.get("contest_type"), meta.get("strategy"), float(meta.get("bankroll") or 0), float(meta.get("amount_played") or 0),
        int(meta.get("num_entries") or 1), float(meta.get("entry_fee") or 0),
        float(meta.get("bankroll_pct") or 0), float(meta.get("slate_rating") or 0), meta.get("slate_label"), float(meta.get("recommended_br_pct") or 0),
        int(lineup_number), json.dumps(lineup), json.dumps(metrics), meta.get("notes", ""), meta.get("log_text", "")
    ))
    con.commit(); con.close()


def load_decisions() -> pd.DataFrame:
    init_memory_db()
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM decisions ORDER BY id DESC", con)
    con.close()
    if df.empty: return df
    # Flatten a few key metrics for filters and summary tables.
    flat=[]
    for _,r in df.iterrows():
        try: m=json.loads(r.get("metrics_json") or "{}")
        except Exception: m={}
        flat.append(m)
    mdf=pd.DataFrame(flat)
    for c in ["CKK","FPE","Confidence","PBI","MLB Stack Score","Primary Stack Team","Stack","Matchup"]:
        if c in mdf.columns: df[c]=mdf[c]
    return df


def update_result(decision_id: int, winnings: float, amount_played: float, cashed: bool, notes: str):
    init_memory_db()
    profit = float(winnings) - float(amount_played)
    con = sqlite3.connect(DB_PATH); cur = con.cursor()
    cur.execute("""
        UPDATE decisions
        SET result_entered=1, winnings=?, profit_loss=?, cashed=?, notes=?
        WHERE id=?
    """, (float(winnings), profit, 1 if cashed else 0, notes, int(decision_id)))
    con.commit(); con.close()


def slate_size_bucket(n):
    try: n=int(n)
    except Exception: return "Unknown"
    if n<=2: return "1-2 games"
    if n<=5: return "3-5 games"
    if n<=8: return "6-8 games"
    if n<=11: return "9-11 games"
    return "12+ games"


def amount_bucket(x):
    try: x=float(x)
    except Exception: return "Unknown"
    if x<=10: return "$1-$10"
    if x<=25: return "$11-$25"
    if x<=50: return "$26-$50"
    if x<=100: return "$51-$100"
    return "$100+"


def infer_slate_type(name):
    s=str(name).lower()
    if "showdown" in s or "sd" in s: return "Showdown"
    if "main" in s: return "Main"
    if "early" in s: return "Early"
    if "afternoon" in s: return "Afternoon"
    if "night" in s: return "Night"
    if "turbo" in s: return "Turbo"
    if "late" in s: return "Late"
    if "secondary" in s: return "Secondary"
    return "Other"

def month_key(date_value):
    try:
        return pd.to_datetime(date_value).strftime("%Y-%m")
    except Exception:
        return "Unknown"

def day_name(date_value):
    try:
        return pd.to_datetime(date_value).strftime("%A")
    except Exception:
        return "Unknown"


st.title("🏆 Drew DFS Command Center v13.13")
st.caption("Vegas Auto-Pull • Fast Smart Import • Mobile Lineups • CKK/FPE/Confidence • DFS Logbook")

with st.sidebar:
    st.header("Settings")
    sport_manual=st.selectbox("Sport override", ["Auto","MLB","NBA","MMA","Other"], index=0)
    auto_weather=st.toggle("Auto-fetch ballpark weather via Open-Meteo API", value=True, help="Uses stadium coordinates from the DK Salaries home team. Roof parks get reduced weather risk.")
    slate_date_for_validation=st.date_input("Slate date for DK salary validation", value=datetime.now().date(), help="Use today's slate date before lock. If DK Salaries contains a different date, the app will block wrong weather/ballpark mapping.")
    st.divider()
    st.subheader("Slate + Bankroll")
    manual_num_games=st.number_input("Number of games on slate", min_value=1, max_value=20, value=8, step=1)
    bankroll=st.number_input("Bankroll $", min_value=0.0, value=1000.0, step=50.0)
    risk_pref=st.selectbox("Risk preference", ["Conservative","Balanced","Aggressive"], index=1)
    contest_type=st.selectbox("Contest type", ["Single Entry","3-Max","20-Max","150-Max","Cash/Double-Up","Other"], index=0)
    slate_strategy=st.selectbox("Slate Strategy", ["🤖 CKK Optimal","🎯 Ace Pitching + Value Bats","💥 Spend Up on Offense","⚖️ Balanced Build","🔥 Full Leverage","📈 Eat Chalk Pitching / Fade Chalk Bats","📉 Fade Chalk Pitching / Eat Chalk Bats"], index=0)
    num_entries=st.number_input("Entries played", min_value=1, max_value=150, value=1, step=1)
    entry_fee=st.number_input("Entry fee $", min_value=0.0, value=20.0, step=1.0)
    amount_played=float(num_entries)*float(entry_fee)
    st.caption(f"Total amount played: ${amount_played:,.2f}")
    slate_name=st.text_input("Slate name", value="MLB Main Slate")
    slate_date=st.date_input("Slate date")
    slate_type=st.selectbox("Slate type", ["Auto","Main","Early","Afternoon","Night","Late","Turbo","Showdown","Secondary","Other"], index=0)
    resolved_slate_type = infer_slate_type(slate_name) if slate_type == "Auto" else slate_type
    st.caption(f"Log date grouping: {month_key(slate_date)} • {day_name(slate_date)} • {resolved_slate_type}")
    st.divider()
    st.subheader("Vegas API")
    cfg = load_config()
    saved_key = cfg.get("odds_api_key", "")
    odds_api_key=st.text_input("The Odds API key", value=saved_key, type="password", help="Paste your The Odds API key once. Save it locally and the app will auto-pull MLB totals/moneylines after Analyze Portfolio.")
    vc1, vc2 = st.columns(2)
    with vc1:
        if st.button("💾 Save API key"):
            cfg["odds_api_key"] = odds_api_key.strip()
            if save_config(cfg): st.success("Saved locally.")
            else: st.error("Could not save config.")
    with vc2:
        if st.button("🧪 Test Vegas"):
            events, msg = fetch_oddsapi_mlb(odds_api_key.strip())
            if events: st.success(msg)
            else: st.warning(msg)
    st.caption("Tip: upload all slate CSVs at once. Weather is pulled live from Open-Meteo. Vegas is pulled live from The Odds API when connected.")

uploads=st.file_uploader("📁 Drag/drop all slate CSVs here", type=["csv"], accept_multiple_files=True)

# Reset analysis when the uploaded file set changes. This keeps upload/classification fast
# and prevents expensive weather/vegas/trend calculations from running immediately.
upload_sig = tuple((u.name, getattr(u, "size", 0)) for u in (uploads or []))
if st.session_state.get("upload_sig") != upload_sig:
    st.session_state["upload_sig"] = upload_sig
    st.session_state["analysis_ready"] = False

classified: Dict[str, Tuple[str,pd.DataFrame]]={}
unknown=[]
if uploads:
    with st.spinner("Reading and classifying uploaded sheets..."):
        for up in uploads:
            try:
                df=clean_cols(read_csv(up)); kind=classify_file(up.name, df)
                if kind=="Unknown": unknown.append((up.name,df))
                else: classified[kind]=(up.name,df)
            except Exception as e:
                st.error(f"Could not read {up.name}: {e}")

st.subheader("Smart Import Status")
needed_base=["Portfolio Manager"]
needed_mlb=["DK Salaries","MLB Matchups Master","Park Factors","Team Gamelogs","Hitter Gamelogs","Pitcher Gamelogs","Scoring %"]
cols=st.columns(4)
all_types=["Portfolio Manager","ROO Projections","DK Salaries","MLB Matchups Master","Park Factors","Team Gamelogs","Hitter Gamelogs","Pitcher Gamelogs","Scoring %"]
for n,t in enumerate(all_types):
    with cols[n%4]:
        if t in classified:
            st.success(f"✅ {t}\n\n{classified[t][0]}" + (f"\n\nLatest: {sheet_max_date(classified[t][1])}" if sheet_max_date(classified[t][1]) else ""))
        else:
            st.info(f"⬜ {t}")
if unknown:
    with st.expander("Unknown files"):
        for name,df in unknown: st.write(name, list(df.columns)[:12])

pm=classified.get("Portfolio Manager",(None,None))[1]
roo=classified.get("ROO Projections",(None,None))[1]
dk=classified.get("DK Salaries",(None,None))[1]
park=classified.get("Park Factors",(None,None))[1]
team=classified.get("Team Gamelogs",(None,None))[1]
hitter_logs=classified.get("Hitter Gamelogs",(None,None))[1]
pitcher_logs=classified.get("Pitcher Gamelogs",(None,None))[1]
# For team trend context, prefer fresh hitter logs over stale team logs when available.
team_for_trends = hitter_logs if hitter_logs is not None else team
scoring=classified.get("Scoring %",(None,None))[1]
master=classified.get("MLB Matchups Master",(None,None))[1]

sport="Unknown"
if pm is not None:
    c=set(str(x).upper() for x in pm.columns)
    sport="MLB" if len(c & {"SP1","SP2","P","C","1B","2B","3B","SS","OF1","OF2","OF3"})>=5 else "NBA" if len(c & {"PG","SG","SF","PF","C","G","F","UTIL"})>=5 else "Unknown"
if sport_manual != "Auto": sport=sport_manual
st.write(f"Detected sport: **{sport}**")

if pm is None:
    st.warning("Upload a Portfolio Manager export to unlock analysis.")
    st.stop()

st.info("Files are imported. Click Analyze Portfolio when you are ready to run the heavier scoring, weather, Vegas, and trend calculations.")
col_analyze, col_clear = st.columns([1, 4])
with col_analyze:
    if st.button("🚀 Analyze Portfolio", type="primary"):
        st.session_state["analysis_ready"] = True
with col_clear:
    if st.button("Reset analysis"):
        st.session_state["analysis_ready"] = False
        st.rerun()

if not st.session_state.get("analysis_ready", False):
    st.stop()

progress = st.progress(0, text="Starting analysis...")
with st.spinner("Running CKK/FPE/Confidence scoring..."):
    scored=add_scores(pm)
progress.progress(20, text="Base lineup scores complete")

if sport=="MLB":
    with st.spinner("Building DK game → ballpark map..."):
        game_map=build_game_map(dk)
        dk_validation=validate_dk_slate(dk, pm, roo, master, str(slate_date_for_validation) if slate_date_for_validation else None)
    progress.progress(35, text="Ballpark mapping complete")

    st.subheader("🧾 DK Salaries Slate Validation")
    if dk_validation.get("dk_dates"):
        st.caption("DK salary dates detected: " + ", ".join(dk_validation.get("dk_dates", [])))
    if dk_validation.get("dk_matchups"):
        with st.expander("Raw DK Game Info matchups detected"):
            st.write(dk_validation.get("dk_matchups", []))
    if not dk_validation.get("valid", False):
        for w in dk_validation.get("warnings", []):
            st.error("⚠️ " + w)
        st.warning("Weather, ballpark, and Vegas matchup mapping are skipped so the app does not grade the wrong slate. Upload the correct DK Salaries file for this slate, then click Analyze Portfolio again.")
        game_map_for_live = pd.DataFrame()
    else:
        st.success("DK Salaries slate looks consistent. Weather/ballpark/Vegas mapping enabled.")
        game_map_for_live = game_map

    with st.spinner("Fetching/caching ballpark weather..."):
        weather=summarize_weather(game_map_for_live, None, auto_weather)
    progress.progress(50, text="Weather complete")
    with st.spinner("Connecting/caching Vegas odds if API key is provided..."):
        vegas=build_vegas_table(game_map_for_live, odds_api_key)
    progress.progress(65, text="Vegas step complete")
    with st.spinner("Adding MLB context to lineups..."):
        scored=add_mlb_context(scored, game_map_for_live, weather, park, team_for_trends, scoring, master)
    progress.progress(75, text="MLB lineup context complete")

    st.subheader("🌦️ MLB Weather Risk by Matchup and Teams")
    if weather.empty:
        st.warning("Upload DK Salaries with Game Info to map teams → home ballpark → live weather API risk.")
    else:
        st.dataframe(weather, use_container_width=True, hide_index=True)

    st.subheader("🏟️ DK Salaries Game → Ballpark Map")
    if not game_map.empty: st.dataframe(game_map[["Matchup","Away","Home","Ballpark","City","Roof/Potential Roof"]], use_container_width=True, hide_index=True)

    st.subheader("🎰 Vegas Impact by Matchup")
    if vegas.empty:
        st.info("Upload DK Salaries to map matchups. Add a The Odds API key in the sidebar for live totals/moneylines.")
    else:
        if "Vegas Connected" in vegas.columns and not vegas["Vegas Connected"].fillna(False).any():
            st.warning("Vegas is NOT connected. Stack ratings are excluding Vegas from the formula instead of using fake neutral 50s. Add/check your Odds API key to enable live odds.")
        else:
            st.success("Vegas connected. Live totals/moneylines are being used in Stack Score and Stack Confidence.")
        st.dataframe(vegas, use_container_width=True, hide_index=True)

    with st.spinner("Building trend/leverage engines..."):
        pitcher_trends=make_pitcher_trends(roo, game_map_for_live, weather, team_for_trends, scoring, master, pitcher_logs)
        hitter_trends=make_hitter_trends(roo, game_map_for_live, weather, team_for_trends, scoring, master, hitter_logs)
        stack_trends=make_stack_trends(scored, weather, park, team_for_trends, scoring, master, vegas)
        upside_stacks=make_upside_stacks(scoring)
        position_leverage=make_position_leverage(roo)
        scored=apply_trend_adjustments(scored, stack_trends)
    progress.progress(100, text="Analysis complete")
else:
    pitcher_trends=pd.DataFrame(); hitter_trends=pd.DataFrame(); stack_trends=pd.DataFrame(); upside_stacks=pd.DataFrame(); position_leverage=pd.DataFrame(); weather=pd.DataFrame(); vegas=pd.DataFrame()
    progress.progress(100, text="Analysis complete")

st.subheader("🏆 Portfolio Summary")
metrics=st.columns(6)
for col,label in zip(metrics,["CKK","FPE","Confidence","PBI","Print Probability","MLB Stack Score" if sport=="MLB" else "CKK"]):
    if label in scored.columns: col.metric(label, f"{scored[label].mean():.1f}")

if sport=="MLB":
    slate=calculate_slate_rating(manual_num_games, weather, stack_trends, scored, risk_pref, vegas)
    st.subheader("🎯 Slate Rating + Bankroll Coach")
    scols=st.columns(5)
    scols[0].metric("Slate Rating", f"{slate['Slate Rating']}/100")
    scols[1].metric("Slate Type", slate["Slate Label"])
    scols[2].metric("Recommended BR", f"{slate['Recommended BR %']}%")
    scols[3].metric("Dollar Amount", f"${bankroll*slate['Recommended BR %']/100:,.0f}")
    scols[4].metric("Games", manual_num_games)
    st.caption(slate["Reasons"])

    tab1,tab2,tab3,tab4,tab5,tab6,tab7,tab8=st.tabs(["🚀 Upside Stacks","📈 Stack Trend Engine","🔥 Hitter Trend Engine","⚾ Pitcher Trend Engine","🧬 IF/OF Leverage","🧠 Slate Story","📡 Live Stack Tracker","🎯 Slate Coach"] )
    with tab1:
        st.caption("James-style PayDirt scoring-percentages view. Defaults to teams with 8+ Runs ≥ 25%, then ranks upside by 8+ Runs, Top Score %, Avg Score, Win %, and ownership leverage.")
        if upside_stacks.empty:
            st.info("Upload the PayDirt Scoring Percentages sheet to populate Upside Stacks.")
        else:
            min_eight = st.slider("Minimum 8+ Runs %", 0, 60, 25, 1)
            mode = st.radio("Stack pool mode", ["Strict James Rule", "Include contrarian 20–24%", "Show all"], horizontal=True)
            view = upside_stacks.copy()
            if mode == "Strict James Rule":
                view = view[view["8+ Runs %"] >= min_eight]
            elif mode == "Include contrarian 20–24%":
                view = view[view["8+ Runs %"] >= min(20, min_eight)]
            st.dataframe(view[[c for c in ["Upside Rank","Team","Upside Grade","Upside Recommendation","James Pool","Upside Score","8+ Runs %","Top Score %","Avg Score","Team Own %","Win %","Upside Leverage","Opp SP","Prio","Why Upside"] if c in view.columns]], use_container_width=True, hide_index=True)
            st.caption("Core pool = 8+ Runs ≥ 25%. Top Score % helps find first-place stack ceiling; Upside Leverage highlights ceiling relative to ownership.")
    with tab2:
        st.caption("Combines team recent offense, scoring/master sheet, park factor, weather, portfolio CKK/FPE, and leverage.")
        if stack_trends.empty: st.info("Upload MLB portfolio + DK salaries + any trend/scoring/master sheets to populate stack trends.")
        else: st.dataframe(stack_trends, use_container_width=True, hide_index=True)
    with tab3:
        st.caption("Uses ROO projection/ceiling/value/ownership plus team trend and weather context. Advanced Statcast/pitch-type data can be added when available.")
        if hitter_trends.empty: st.info("Upload ROO projections to populate hitter trends.")
        else: st.dataframe(hitter_trends[[c for c in ["Player","Position","Team","Salary","Median","Ceiling","Ownership","Recent Hitter Log Score","Hitter Trend Score","Hitter Trend Grade","Ceiling Rating","Value Rating","Boom Probability","Why Today"] if c in hitter_trends.columns]].head(80), use_container_width=True, hide_index=True)
    with tab4:
        st.caption("Uses ROO pitcher projection/ceiling/value/ownership. Last 3/5/10 starts, K/BB, velocity, umpire, pitch-type effectiveness can plug in next when source sheets/APIs are added.")
        if pitcher_trends.empty: st.info("Upload ROO projections with pitchers to populate pitcher trends.")
        else: st.dataframe(pitcher_trends[[c for c in ["Player","Team","Salary","Median","Ceiling","Ownership","Recent Pitcher Log Score","Pitcher Trend Score","Pitcher Trend Grade","Hot/Neutral/Cold","Risk Meter","Ceiling Meter","Bust Probability","Why Today"] if c in pitcher_trends.columns]], use_container_width=True, hide_index=True)
    with tab5:
        st.caption("Separate IF/OF leverage using ownership, projection, ceiling, salary value, and trend score.")
        if position_leverage.empty: st.info("Upload ROO projections to populate IF/OF leverage.")
        else:
            group=st.selectbox("Position group", ["All","IF","OF"], key="poslevgroup")
            view=position_leverage if group=="All" else position_leverage[position_leverage["Position Group"].eq(group)]
            st.dataframe(view[[c for c in ["Player","Position","Position Group","Team","Salary","Median","Ceiling","Ownership","Position Leverage Score","Leverage Tag"] if c in view.columns]].head(100), use_container_width=True, hide_index=True)
    with tab6:
        st.markdown("### Why Today? / Slate Story")
        st.write(slate_story(stack_trends, pitcher_trends, hitter_trends, weather))
        if not stack_trends.empty:
            st.write("**Top stack explanations**")
            st.dataframe(stack_trends[["Team","Overall Stack Grade","Stack Trend Score","Boom Score","Bust Risk","Leverage Grade","Why Today"]].head(10), use_container_width=True, hide_index=True)
    with tab7:
        st.caption("Framework for after-lock live tracking. Current build shows stack exposure/contribution structure; live DK scoring feed can be plugged in later.")
        if "Primary Stack Team" in scored.columns:
            live=scored.groupby("Primary Stack Team", dropna=False).agg(Lineups=("Primary Stack Team","size"), Avg_CKK=("CKK","mean"), Avg_FPE=("FPE","mean"), Avg_Trend_CKK=("CKK Trend Adj" if "CKK Trend Adj" in scored.columns else "CKK","mean")).reset_index()
            st.dataframe(live, use_container_width=True, hide_index=True)
    with tab8:
        st.markdown("### Slate Coach")
        st.write(f"**{slate['Slate Label']}** — Recommended bankroll exposure: **{slate['Recommended BR %']}%** (${bankroll*slate['Recommended BR %']/100:,.0f}).")
        detail=pd.DataFrame([{k:v for k,v in slate.items() if k not in ['Reasons']}])
        st.dataframe(detail, use_container_width=True, hide_index=True)
        st.markdown("**Why:** " + slate['Reasons'])
        if not stack_trends.empty:
            st.markdown("**Playable stack thresholds:** A-/A/A+ are core candidates, B/B+ are playable, B- is mini/secondary, C+ is contrarian only.")
            st.dataframe(stack_trends[[c for c in ["Team","Overall Stack Grade","Stack Trend Score","Stack Confidence","Stack Recommendation","Vegas Connected","Vegas Score","Implied Team Total","Weather Risk","Leverage Grade","Why Today"] if c in stack_trends.columns]].head(20), use_container_width=True, hide_index=True)

st.subheader("📊 Lineup Scores")
scored = scored.copy()
if "Lineup #" not in scored.columns:
    scored.insert(0, "Lineup #", np.arange(1, len(scored)+1))
scored = add_lineup_display_columns(scored)
roster_display_cols = [c for c in ROSTER_COLS if c in scored.columns]

# Mobile-friendly lineup browser + stack/team filters
all_stack_teams = sorted([str(x) for x in scored.get("Primary Stack Team", pd.Series(dtype=str)).dropna().unique() if str(x).strip() and str(x) != "None"])
all_matchups = sorted([str(x) for x in scored.get("Matchup", pd.Series(dtype=str)).dropna().unique() if str(x).strip() and str(x) != "Unknown"])
filter_cols = st.columns([1.2,1.2,1,1])
selected_teams = filter_cols[0].multiselect("Filter by stack/team", all_stack_teams, help="Show lineups containing these stack teams. Works best with Primary Stack Team; also checks Stack/Matchup/roster text.")
selected_matchups = filter_cols[1].multiselect("Filter by matchup", all_matchups)
min_ckk = filter_cols[2].slider("Min CKK", 0, 100, 0, 1)
min_fpe = filter_cols[3].slider("Min FPE", 0, 100, 0, 1)

filtered_scored = scored.copy()
if selected_teams:
    filtered_scored = filtered_scored[filtered_scored.apply(lambda r: lineup_matches_team(r, selected_teams), axis=1)]
if selected_matchups and "Matchup" in filtered_scored.columns:
    filtered_scored = filtered_scored[filtered_scored["Matchup"].isin(selected_matchups)]
if "CKK" in filtered_scored.columns:
    filtered_scored = filtered_scored[pd.to_numeric(filtered_scored["CKK"], errors="coerce").fillna(0) >= min_ckk]
if "FPE" in filtered_scored.columns:
    filtered_scored = filtered_scored[pd.to_numeric(filtered_scored["FPE"], errors="coerce").fillna(0) >= min_fpe]

st.caption(f"Showing {len(filtered_scored)} of {len(scored)} lineups after filters.")
view_mode = st.radio("Lineup view", ["📱 Mobile cards", "📊 Table", "🧾 Full roster table"], horizontal=True)
sorted_lineups = filtered_scored.sort_values("PBI", ascending=False) if "PBI" in filtered_scored.columns else filtered_scored
show_cols=[c for c in ["Lineup #","Lineup Players","Decision","CKK","FPE","Confidence","PBI","Print Probability","MLB CKK","CKK Trend Adj","FPE Trend Adj","Trend Adjustment","MLB Stack Score","Primary Stack Team","Matchup","Ballpark","Home/Away","Weather Label","Weather Risk","Park Score","Team/Master Trend Score","Win%","Finish_percentile","Lineup Edge","Geomean","Diversity","Weighted Own","Dupes","median","salary","Stack"] if c in scored.columns]
if view_mode == "📱 Mobile cards":
    max_cards = st.slider("Max cards to show", 5, 75, 25, 5)
    render_lineup_cards(sorted_lineups, max_cards=max_cards)
elif view_mode == "📊 Table":
    st.dataframe(sorted_lineups[show_cols], use_container_width=True, hide_index=True)
else:
    full_cols=[c for c in ["Lineup #","Stack","salary","median","CKK","FPE","Confidence","PBI"] + roster_display_cols if c in scored.columns]
    st.dataframe(sorted_lineups[full_cols], use_container_width=True, hide_index=True)

with st.expander("👀 Full roster columns for every lineup", expanded=False):
    full_cols=[c for c in ["Lineup #","Stack","salary","median","CKK","FPE","Confidence","PBI"] + roster_display_cols if c in scored.columns]
    st.dataframe(sorted_lineups[full_cols], use_container_width=True, hide_index=True)

st.subheader("⭐ Lock My Lineup / DFS Logbook + Slate Date History")
st.caption("Pick the lineup(s) you actually played, enter how many entries and the entry fee, then save the log. After the slate, enter winnings and the app tracks ROI automatically.")
select_cols=[c for c in ["Lineup #","Lineup Players","CKK","FPE","Confidence","PBI","Print Probability","MLB CKK","CKK Trend Adj","FPE Trend Adj","MLB Stack Score","Primary Stack Team","Stack","Matchup","Weather Risk","Decision"] if c in scored.columns]
select_df=scored[select_cols].sort_values("PBI", ascending=False).copy()
select_df.insert(0, "Played", False)
edited=st.data_editor(select_df, use_container_width=True, hide_index=True, key="played_lineup_editor", column_config={"Played": st.column_config.CheckboxColumn("Played")})
played_nums=edited.loc[edited["Played"].eq(True), "Lineup #"].tolist() if "Played" in edited.columns else []
mem_cols=st.columns(4)
mem_cols[0].metric("Selected lineups", len(played_nums))
mem_cols[1].metric("Entries", int(num_entries))
mem_cols[2].metric("Amount played", f"${amount_played:,.2f}")
mem_cols[3].metric("Bankroll %", f"{(amount_played/bankroll*100) if bankroll else 0:.1f}%")
if played_nums:
    with st.expander("✅ Selected lineup roster preview", expanded=True):
        preview_cols=[c for c in ["Lineup #","Lineup Players","Stack","salary","median","CKK","FPE","Confidence","PBI"] + roster_display_cols if c in scored.columns]
        st.dataframe(scored.loc[scored["Lineup #"].isin(played_nums), preview_cols], use_container_width=True, hide_index=True)
log_text=st.text_area("What did you play?", placeholder="Example: 1 lineup in $20 SE. Played Reds 4-man / Blue Jays 2-man / CWS one-off. Ate chalk pitcher and faded chalk bats.")
notes=st.text_area("Extra notes optional", placeholder="Late news, weather concerns, why you chose it, or what you want to review later.")
if st.button("💾 Save Today's Decision", type="primary", disabled=(len(played_nums)==0)):
    slate_score_val = slate.get("Slate Rating", 0) if sport=="MLB" and 'slate' in globals() else 0
    slate_label_val = slate.get("Slate Label", "") if sport=="MLB" and 'slate' in globals() else ""
    rec_br_val = slate.get("Recommended BR %", 0) if sport=="MLB" and 'slate' in globals() else 0
    meta={"slate_date": slate_date, "sport": sport, "slate_name": slate_name, "slate_type": resolved_slate_type, "slate_month": month_key(slate_date), "slate_day": day_name(slate_date), "slate_size": manual_num_games, "contest_type": contest_type, "strategy": slate_strategy, "bankroll": bankroll, "amount_played": amount_played, "num_entries": int(num_entries), "entry_fee": entry_fee, "bankroll_pct": (amount_played/bankroll*100) if bankroll else 0, "slate_rating": slate_score_val, "slate_label": slate_label_val, "recommended_br_pct": rec_br_val, "notes": notes, "log_text": log_text}
    for ln in played_nums:
        row=scored.loc[scored["Lineup #"].eq(ln)].iloc[0]
        save_decision_record(meta, row, int(ln))
    st.success(f"Saved {len(played_nums)} played lineup log(s): {int(num_entries)} entries × ${entry_fee:,.2f} = ${amount_played:,.2f}.")

with st.expander("📚 My DFS Logbook + Slate Date History / Results Tracker", expanded=False):
    hist=load_decisions()
    if hist.empty:
        st.info("No saved decisions yet. Lock a lineup and click Save Today's Decision to start building your history.")
    else:
        if "slate_month" not in hist.columns or hist["slate_month"].fillna("").eq("").all():
            hist["slate_month"] = hist["slate_date"].map(month_key)
        if "slate_day" not in hist.columns or hist["slate_day"].fillna("").eq("").all():
            hist["slate_day"] = hist["slate_date"].map(day_name)
        if "slate_type" not in hist.columns or hist["slate_type"].fillna("").eq("").all():
            hist["slate_type"] = hist["slate_name"].map(infer_slate_type)
        hist["Slate Size Bucket"]=hist["slate_size"].map(slate_size_bucket)
        hist["Amount Bucket"]=hist["amount_played"].map(amount_bucket)
        completed=hist[hist["result_entered"].eq(1)].copy()
        hcols=st.columns(5)
        hcols[0].metric("Saved decisions", len(hist))
        hcols[1].metric("Completed results", len(completed))
        if not completed.empty:
            total_profit=pd.to_numeric(completed["profit_loss"], errors="coerce").fillna(0).sum()
            total_played=pd.to_numeric(completed["amount_played"], errors="coerce").fillna(0).sum()
            roi=(total_profit/total_played*100) if total_played else 0
            hcols[2].metric("Profit/Loss", f"${total_profit:,.0f}")
            hcols[3].metric("ROI", f"{roi:.1f}%")
            hcols[4].metric("Cash Rate", f"{completed['cashed'].mean()*100:.1f}%")
        pending=hist[hist["result_entered"].eq(0)].copy()
        st.markdown("#### Enter result manually")
        if pending.empty:
            st.success("No pending results.")
        else:
            choice=st.selectbox("Select saved decision", pending["id"].tolist(), format_func=lambda x: f"#{x} | {pending.loc[pending['id'].eq(x),'slate_date'].iloc[0]} | Lineup {pending.loc[pending['id'].eq(x),'lineup_number'].iloc[0]} | {pending.loc[pending['id'].eq(x),'strategy'].iloc[0]}")
            amt=float(pending.loc[pending["id"].eq(choice),"amount_played"].iloc[0] or 0)
            winnings=st.number_input("Winnings $", min_value=0.0, value=0.0, step=5.0, key="result_winnings")
            cashed=st.checkbox("Cashed?", value=winnings>0)
            result_notes=st.text_input("Result notes optional", value="")
            if st.button("Save Result"):
                update_result(choice, winnings, amt, cashed, result_notes)
                st.success("Result saved. Reopen/refresh this section to see updated lifetime stats.")
        st.markdown("#### History table")
        view_cols=[c for c in ["id","slate_date","slate_month","slate_day","sport","slate_name","slate_type","Slate Size Bucket","Amount Bucket","contest_type","strategy","num_entries","entry_fee","amount_played","bankroll_pct","slate_rating","recommended_br_pct","lineup_number","CKK","FPE","Confidence","PBI","MLB Stack Score","Primary Stack Team","Stack","Matchup","log_text","result_entered","winnings","profit_loss","cashed","notes"] if c in hist.columns]
        st.dataframe(hist[view_cols], use_container_width=True, hide_index=True)
        if not completed.empty:
            st.markdown("#### What works by slate size, amount played, and slate type")
            group_cols=["Slate Size Bucket","Amount Bucket","slate_type","strategy"]
            agg=completed.groupby(group_cols, dropna=False).agg(Slates=("id","count"), Amount_Played=("amount_played","sum"), Profit=("profit_loss","sum"), Cash_Rate=("cashed","mean"), Avg_CKK=("CKK","mean"), Avg_FPE=("FPE","mean"), Avg_Confidence=("Confidence","mean")).reset_index()
            agg["ROI %"]=np.where(agg["Amount_Played"]>0, agg["Profit"]/agg["Amount_Played"]*100, 0).round(1)
            agg["Cash_Rate"]=(agg["Cash_Rate"]*100).round(1)
            st.dataframe(agg.sort_values(["ROI %","Slates"], ascending=False), use_container_width=True, hide_index=True)
            st.markdown("#### Monthly performance")
            monthly=completed.groupby(["slate_month","sport"], dropna=False).agg(Slates=("id","count"), Amount_Played=("amount_played","sum"), Profit=("profit_loss","sum"), Cash_Rate=("cashed","mean")).reset_index()
            monthly["ROI %"]=np.where(monthly["Amount_Played"]>0, monthly["Profit"]/monthly["Amount_Played"]*100, 0).round(1)
            monthly["Cash_Rate"]=(monthly["Cash_Rate"]*100).round(1)
            st.dataframe(monthly.sort_values("slate_month", ascending=False), use_container_width=True, hide_index=True)

st.subheader("🤖 What Would Drew Do?")
weak=scored.sort_values("PBI").head(min(10,len(scored)))
strong=scored.sort_values("PBI", ascending=False).head(min(10,len(scored)))
c1,c2=st.columns(2)
with c1:
    st.write("**Top keep/build-around lineups**")
    st.dataframe(strong[[c for c in ["Lineup #","Lineup Players","PBI","CKK","FPE","Confidence","Decision","Primary Stack Team","Stack","Matchup","Weather Label"] if c in strong.columns]], hide_index=True, use_container_width=True)
with c2:
    st.write("**First lineups to review/remove**")
    st.dataframe(weak[[c for c in ["Lineup #","Lineup Players","PBI","CKK","FPE","Confidence","Decision","Primary Stack Team","Stack","Matchup","Weather Label"] if c in weak.columns]], hide_index=True, use_container_width=True)

csv=scored.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download scored portfolio CSV", csv, file_name="ckk_scored_portfolio_v13.csv", mime="text/csv")
