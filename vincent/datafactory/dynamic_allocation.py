# Dynamic surplus allocation: coding reserve untouched.
DAY_LIMIT=10000000;H5_LIMIT=4000000;CODING_DAY=5000000;CODING_H5=2000000;EXTERNAL_UPPER=150000
def safe_surplus(day_used=0,h5_used=0,outstanding=0):
	return max(0,DAY_LIMIT-CODING_DAY-EXTERNAL_UPPER-day_used-outstanding),max(0,H5_LIMIT-CODING_H5-EXTERNAL_UPPER-h5_used-outstanding)
def hourly_budget(consumer,day_used=0,h5_used=0,outstanding=0):
	day,h5=safe_surplus(day_used,h5_used,outstanding)
	share=0.5
	return int(min(day/24,h5/5)*share)
def dataset_candidates(day_used=0,h5_used=0,outstanding=0):
	return max(0,min(60,hourly_budget('dataset',day_used,h5_used,outstanding)//15000))
