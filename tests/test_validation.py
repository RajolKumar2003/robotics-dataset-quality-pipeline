import pandas as pd
from pathlib import Path
from src.validate_dataset import validate

def test_pipeline_creates_outputs(tmp_path):
    df=pd.DataFrame({
      "episode":[0,0,0],"step":[0,1,2],"timestamp_s":[0.,.02,.04],
      "target_x_m":[.5,.5,.5],"target_y_m":[.1,.1,.1],
      "joint1_rad":[.1,.1,.1],"joint2_rad":[.2,.2,.2],
      "joint1_velocity_rad_s":[0.,0.,0.],"joint2_velocity_rad_s":[0.,0.,0.],
      "ee_x_m":[.5,.5,.5],"ee_y_m":[.1,.1,.1],"position_error_m":[0.,0.,0.]})
    src=tmp_path/"input.csv"; df.to_csv(src,index=False)
    out=tmp_path/"out"; report=validate(src,out,expected_dt=.02)
    assert report["row_count"]==3
    assert (out/"quality_report.json").exists()
    assert (out/"dataset_manifest.json").exists()
