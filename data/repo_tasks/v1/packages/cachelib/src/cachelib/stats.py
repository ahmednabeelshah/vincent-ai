class Stats:
    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def record_hit(self):
        self.hits += 1

    def record_miss(self):
        self.misses += 1

    def record_eviction(self):
        self.evictions += 1

    def snapshot(self):
        total = self.hits + self.misses
        ratio = round(self.hits / total, 4) if total else 0.0
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions, "hit_ratio": ratio}
