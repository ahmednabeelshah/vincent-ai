import json,unittest
from scripts import vincent_experiment_queue as q
class Fake:
    def __init__(self):self.issue={"title":q.TITLE,"state":"open","body":q.MARKER+'{"claimed":{}}'}
    def get(self,path):return self.issue.copy()
    def patch(self,path,data):self.issue.update(data)
class Queue(unittest.TestCase):
    def test_unique_finite(self):
        f=Fake()
        for i,t in enumerate(q.TASKS,100):
            self.assertEqual(q.claim(f,str(i)),t)
            self.assertEqual(q.claim(f,str(i)),"")
        self.assertEqual(q.claim(f,"999"),"")
    def test_pause(self):
        f=Fake();f.issue["state"]="closed"
        self.assertEqual(q.claim(f,"1"),"")
    def test_fail_closed(self):
        f=Fake();f.issue["body"]="invalid"
        with self.assertRaises(Exception):q.claim(f,"1")
    def test_ownership(self):
        f=Fake();f.issue["title"]="other"
        with self.assertRaises(Exception):q.claim(f,"1")
