from vincent.datafactory.dynamic_allocation import safe_surplus,hourly_budget,dataset_candidates
def test_surplus():
	assert safe_surplus()==(4850000,1850000)
def test_budget():
	assert hourly_budget('teacher')==185000
	assert dataset_candidates()==12
def test_exhausted():
	assert hourly_budget('teacher',day_used=4850000)==0
	assert dataset_candidates(h5_used=1850000)==0
