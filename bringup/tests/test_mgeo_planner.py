import unittest,sys,json,tempfile,math
from pathlib import Path
import numpy as np
from morai_navigation.planner_core import Planner
class Tests(unittest.TestCase):
 def make(self,path):
  links=[dict(idx='a',from_node_idx='0',to_node_idx='1',points=[[x,0,0] for x in range(11)]),dict(idx='b',from_node_idx='1',to_node_idx='2',points=[[x,0,0] for x in range(10,21)])]
  path.with_name('node_set.json').write_text(json.dumps([dict(idx=str(i),point=[i*10,0,0]) for i in range(3)]))
  path.write_text(json.dumps(links));return Planner(path)
 def test_chain(self):
  with tempfile.TemporaryDirectory() as d:
   p=self.make(Path(d)/'links');xy,ids=p.route([2,0,0],[18,0,0]);self.assertEqual(ids,['a','b']);np.testing.assert_allclose(xy[[0,-1]],[[2,0],[18,0]])
 def test_reverse_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=self.make(Path(d)/'links')
   with self.assertRaises(ValueError):p.route([18,0,0],[2,0,0])
 def test_heading_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=self.make(Path(d)/'links')
   with self.assertRaises(ValueError):p.route([2,0,math.pi],[18,0,0])

 def test_missing_node_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'links';self.make(path)
   path.with_name('node_set.json').write_text('[]')
   with self.assertRaisesRegex(ValueError,'missing node'):Planner(path)
 def test_nodes_and_shortest_branch(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'links';self.make(path)
   links=json.loads(path.read_text())
   links.append(dict(idx='detour',from_node_idx='1',to_node_idx='2',points=[[10,0,0],[10,10,0],[20,10,0],[20,0,0]]))
   links.append(dict(idx='c',from_node_idx='2',to_node_idx='3',points=[[x,0,0] for x in range(20,31)]))
   nodes=json.loads(path.with_name('node_set.json').read_text());nodes.append(dict(idx='3',point=[30,0,0]))
   path.with_name('node_set.json').write_text(json.dumps(nodes));path.write_text(json.dumps(links))
   p=Planner(path);xy,ids=p.route([2,0,0],[28,0,0])
   self.assertEqual(ids,['a','b','c']);self.assertEqual(p.last_nodes,['1','2'])
