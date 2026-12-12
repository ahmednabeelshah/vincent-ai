import tempfile
import unittest
from pathlib import Path
from vincent.aws_unified.context_index import ContextIndex
class IndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/"memory.db"
        self.index=ContextIndex(self.path)
    def tearDown(self):
        self.index.db.close();self.tmp.cleanup()
    def test_unicode_and_dedup(self):
        text="हिन्दी 中文 English 🔬\r\n"*500
        source=self.index.ingest("a","source",text)
        self.assertEqual(self.index.reconstruct("a",source),text)
        self.assertEqual(self.index.ingest("a","duplicate",text),source)
    def test_million_word_corpus(self):
        text="anchoralpha "+"ordinary "*500000+"anchorbeta "+"ordinary "*500000+"anchorgamma"
        source=self.index.ingest("a","large",text)
        self.assertEqual(self.index.inventory("a")["whitespace_words"],1000003)
        self.assertEqual(self.index.reconstruct("a",source),text)
        self.index.db.close();self.index=ContextIndex(self.path)
        for word in ("anchoralpha","anchorbeta","anchorgamma"):
            self.assertTrue(any(word in h["text"] for h in self.index.search("a",word)))
    def test_scope_and_snapshot(self):
        self.index.ingest("a","first","needle original")
        self.index.ingest("b","second","needle separate")
        bound=self.index.snapshot("a")
        self.index.ingest("a","third","needle later")
        self.assertEqual([x["text"] for x in self.index.search("a","needle",snapshot=bound)],["needle original"])
        self.assertEqual([x["text"] for x in self.index.page("a",bound)],["needle original"])
    def test_all_pages(self):
        self.index.ingest("a","large","hello "*7000)
        bound=self.index.snapshot("a");after=0;parts=[]
        while True:
            hits=self.index.page("a",bound,after,2)
            if not hits:break
            parts.extend(x["text"] for x in hits);after=hits[-1]["chunk"]
        self.assertEqual("".join(parts),"hello "*7000)
if __name__=="__main__":unittest.main()
