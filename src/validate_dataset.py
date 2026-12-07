"""Validate robotics trajectory datasets and emit a traceable quality report."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED = ["episode","step","timestamp_s","target_x_m","target_y_m",
            "joint1_rad","joint2_rad","joint1_velocity_rad_s","joint2_velocity_rad_s",
            "ee_x_m","ee_y_m","position_error_m"]
NUMERIC = [c for c in REQUIRED if c != 'episode']

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def iqr_outlier_mask(series):
    x=pd.to_numeric(series,errors='coerce'); q1,q3=x.quantile([.25,.75]); iqr=q3-q1
    if pd.isna(iqr) or iqr==0: return pd.Series(False,index=series.index)
    return (x<q1-1.5*iqr)|(x>q3+1.5*iqr)

def validate(input_path:Path, output_dir:Path, expected_dt=None, joint_limit=2.8):
    if not input_path.exists(): raise FileNotFoundError(input_path)
    output_dir.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(input_path)
    absent=[c for c in REQUIRED if c not in raw.columns]
    if absent: raise ValueError(f'Missing required columns: {absent}')
    df=raw.copy()
    for c in NUMERIC: df[c]=pd.to_numeric(df[c],errors='coerce')
    missing=int(df[REQUIRED].isna().sum().sum())
    duplicate_keys=int(df.duplicated(['episode','step']).sum())
    df=df.sort_values(['episode','step']).reset_index(drop=True)
    nonnumeric_episode=int(df['episode'].isna().sum())
    monotonic_episodes=0; interval_values=[]; bad_time_episodes=[]
    for ep,g in df.groupby('episode',dropna=True):
        t=g.timestamp_s.to_numpy()
        good=len(t)<2 or bool(np.all(np.diff(t)>0))
        monotonic_episodes += int(good)
        if not good: bad_time_episodes.append(str(ep))
        if len(t)>1: interval_values.extend(np.diff(t).tolist())
    intervals=np.asarray(interval_values,dtype=float); intervals=intervals[np.isfinite(intervals)]
    nonpositive_intervals=int(np.sum(intervals<=0))
    sampling={'interval_count':int(len(intervals)),
      'mean_interval_s':float(intervals.mean()) if len(intervals) else None,
      'std_interval_s':float(intervals.std()) if len(intervals) else None,
      'min_interval_s':float(intervals.min()) if len(intervals) else None,
      'max_interval_s':float(intervals.max()) if len(intervals) else None,
      'nonpositive_intervals':nonpositive_intervals}
    if expected_dt is not None and len(intervals):
        sampling['expected_interval_s']=float(expected_dt)
        sampling['intervals_outside_tolerance_count']=int(np.sum(np.abs(intervals-expected_dt)>max(1e-6,.05*expected_dt)))
    joint_bad=((df.joint1_rad.abs()>joint_limit)|(df.joint2_rad.abs()>joint_limit))
    outlier_cols=['position_error_m','joint1_velocity_rad_s','joint2_velocity_rad_s']
    outliers={c:int(iqr_outlier_mask(df[c]).sum()) for c in outlier_cols}
    df['joint_limit_violation']=joint_bad
    df['position_error_iqr_flag']=iqr_outlier_mask(df.position_error_m)
    df['timestamp_valid']=True
    for ep in bad_time_episodes:
        try: df.loc[df.episode.astype(str)==ep,'timestamp_valid']=False
        except Exception: pass
    report={
      'dataset_file':input_path.name,'sha256':sha256(input_path),
      'row_count':int(len(df)),'episode_count':int(df.episode.nunique()),
      'missing_required_cells':missing,'invalid_episode_values':nonnumeric_episode,
      'duplicate_episode_step_keys':duplicate_keys,
      'episodes_with_strictly_increasing_timestamps':monotonic_episodes,
      'episodes_with_timestamp_issues':bad_time_episodes,
      'joint_limit_violations':int(joint_bad.sum()),'iqr_outlier_flags':outliers,
      'sampling_interval_statistics':sampling,
      'data_origin_counts':raw['data_origin'].value_counts(dropna=False).to_dict() if 'data_origin' in raw else {'unspecified':len(raw)},
      'validation_policy':'Diagnostic flags do not automatically delete records; review before exclusion.'}
    df.to_csv(output_dir/'validated_trajectories.csv',index=False)
    (output_dir/'quality_report.json').write_text(json.dumps(report,indent=2,default=str))
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    if len(intervals): axs[0].hist(intervals,bins=30)
    axs[0].set(title='Sampling interval distribution',xlabel='Interval (s)',ylabel='Count')
    axs[1].hist(df.position_error_m.dropna(),bins=30)
    axs[1].set(title='Position error distribution',xlabel='Error (m)',ylabel='Count')
    for ax in axs: ax.grid(True,alpha=.25)
    fig.tight_layout(); fig.savefig(output_dir/'quality_dashboard.png',dpi=160); plt.close(fig)
    manifest={'dataset_sha256':report['sha256'],'source_file':input_path.name,
              'validated_output':'validated_trajectories.csv','row_count':len(df),
              'report_file':'quality_report.json'}
    (output_dir/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(report,indent=2,default=str))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--output',type=Path,default=Path('outputs'))
    ap.add_argument('--expected-dt',type=float,default=None)
    ap.add_argument('--joint-limit',type=float,default=2.8)
    a=ap.parse_args(); validate(a.input,a.output,a.expected_dt,a.joint_limit)
