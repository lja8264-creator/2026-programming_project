import sys,unittest
from pathlib import Path
import numpy as np
from morai_navigation.speed_profile import SpeedProfile
class Tests(unittest.TestCase):
 def test_straight_and_end(self):
  s=SpeedProfile(np.column_stack([np.arange(201.),np.zeros(201)]))
  self.assertAlmostEqual(s.at(0),50);self.assertEqual(s.at(200),0);self.assertLess(s.at(190),50)
 def test_corner_and_approach(self):
  straight=np.column_stack([np.arange(0,81,.5),np.zeros(162)])
  t=np.linspace(0,np.pi/2,80);curve=np.column_stack([80.5+15*np.sin(t),15-15*np.cos(t)])
  xy=np.vstack([straight,curve[1:],np.column_stack([np.full(80,95.5),np.linspace(15.5,55,80)])])
  s=SpeedProfile(xy);self.assertAlmostEqual(s.at(0),50)
  self.assertLess(s.at(65),50);self.assertLessEqual(s.at(90),20.00001)
  ds=np.diff(s.arc);v=s.speed_kmh/3.6
  self.assertTrue(np.all(v[:-1]**2<=v[1:]**2+4*ds+1e-8))


def test_local_thirty_cruise_curve_and_destination_braking():
 from morai_navigation.speed_profile import local_speed_limit
 straight=np.column_stack([np.linspace(0,45,181),np.zeros(181)])
 assert abs(local_speed_limit(straight,30)-30)<1e-6
 theta=np.linspace(0,1.5,181);curve=np.column_stack([15*np.sin(theta),15*(1-np.cos(theta))])
 assert local_speed_limit(curve,30)<20
 assert local_speed_limit(straight[:21],30,terminal=True)<17


def test_front_buffer_slows_for_bend_without_moving_the_destination_stop():
 from morai_navigation.speed_profile import local_speed_limit
 straight=np.c_[np.linspace(0.,2.,9),np.zeros(9)]
 assert local_speed_limit(straight,30.,terminal=True,front_buffer=3.5)>0.
 assert local_speed_limit(straight,30.,terminal=True,front_buffer=3.5)==local_speed_limit(straight,30.,terminal=True)
 theta=np.linspace(0.,1.5,101);curve=np.c_[10.+6*np.sin(theta),6*(1-np.cos(theta))]
 path=np.vstack([np.c_[np.linspace(0.,9.75,40),np.zeros(40)],curve])
 assert local_speed_limit(path,30.,front_buffer=3.5)<local_speed_limit(path,30.)
