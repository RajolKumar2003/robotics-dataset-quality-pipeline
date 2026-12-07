import numpy as np
from src.coordinate_frames import transform_points_2d

def test_identity():
    points=np.array([[1.,2.],[0.,-1.]])
    assert np.allclose(transform_points_2d(points,0.,[0.,0.]),points)

def test_translation():
    assert np.allclose(transform_points_2d(np.array([[1.,2.]]),0.,[3.,-1.]),[[4.,1.]])
