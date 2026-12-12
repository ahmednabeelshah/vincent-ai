"""Exact-source persistent context memory. No network calls."""
import hashlib
import sqlite3
import re
import uuid
from pathlib import Path

CHUNK_CHARS = 1500
MAX_BYTES = 128_000_000

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

class ContextIndex:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS sources(
          id TEXT PRIMARY KEY, scope TEXT, name TEXT, digest TEXT,
          bytes INTEGER, chars INTEGER, words INTEGER, UNIQUE(scope,digest));
        CREATE TABLE IF NOT EXISTS passages(
          id INTEGER PRIMARY KEY, source TEXT REFERENCES sources(id),
          offset INTEGER, body TEXT, digest TEXT, UNIQUE(source,offset));
        CREATE VIRTUAL TABLE IF NOT EXISTS passage_search USING fts5(body,content='passages',content_rowid='id');
        CREATE INDEX IF NOT EXISTS scope_index ON sources(scope);
        """)
    def ingest(self, scope, name, text):
        if not isinstance(text,str) or not text or not scope:
            raise ValueError("Nonempty scope and source required")
        size=len(text.encode("utf-8"))
        if size>MAX_BYTES:
            raise ValueError("Source exceeds local storage bound")
        digest=sha(text)
        with self.db:
            old=self.db.execute("SELECT id FROM sources WHERE scope=? AND digest=?",(scope,digest)).fetchone()
            if old:return old[0]
            ident=uuid.uuid4().hex
            self.db.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?)",(ident,scope,name,digest,size,len(text),len(text.split())))
            start=0
            while start<len(text):
                end=min(len(text),start+CHUNK_CHARS)
                if end<len(text):
                    cut=max(text.rfind(" ",start,end),text.rfind("\n",start,end))
                    if cut>=start+CHUNK_CHARS//2:end=cut+1
                body=text[start:end]
                cursor=self.db.execute("INSERT INTO passages(source,offset,body,digest) VALUES(?,?,?,?)",(ident,start,body,sha(body)))
                self.db.execute("INSERT INTO passage_search(rowid,body) VALUES(?,?)",(cursor.lastrowid,body))
                start=end
            return ident
    def ingest_file(self,scope,path):
        p=Path(path)
        if p.stat().st_size>MAX_BYTES:raise ValueError("Source too large")
        return self.ingest(scope,p.name,p.read_bytes().decode("utf-8"))
    def snapshot(self,scope):
        return self.db.execute("SELECT COALESCE(MAX(p.id),0) FROM passages p JOIN sources s ON s.id=p.source WHERE s.scope=?",(scope,)).fetchone()[0]
    def inventory(self,scope):
        n,b,w=self.db.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0),COALESCE(SUM(words),0) FROM sources WHERE scope=?",(scope,)).fetchone()
        return {"sources":n,"bytes":b,"whitespace_words":w,"model_tokens":None}
    def reconstruct(self,scope,source):
        r=self.db.execute("SELECT digest,chars FROM sources WHERE scope=? AND id=?",(scope,source)).fetchone()
        if not r:raise ValueError("Unknown source")
        result=[];offset=0
        for start,body,digest in self.db.execute("SELECT offset,body,digest FROM passages WHERE source=? ORDER BY offset",(source,)):
            if offset!=start or sha(body)!=digest:raise ValueError("Source integrity failure")
            result.append(body);offset+=len(body)
        text="".join(result)
        if len(text)!=r[1] or sha(text)!=r[0]:raise ValueError("Source integrity failure")
        return text
    def rows(self,rows):
        out=[]
        for ident,source,offset,body,digest in rows:
            if sha(body)!=digest:raise ValueError("Passage integrity failure")
            out.append({"chunk":ident,"source":source,"offset":offset,"text":body,"sha256":digest})
        return out
    def search(self,scope,query,limit=8,snapshot=None):
        if type(limit) is not int or not 1<=limit<=32 or len(query)>2000:raise ValueError("Invalid search bounds")
        terms=list(dict.fromkeys(re.findall(r"[^\W_]+",query.casefold())))[:32]
        if not terms:return []
        expression=" OR ".join('"'+t+'"' for t in terms)
        bound=self.snapshot(scope) if snapshot is None else snapshot
        return self.rows(self.db.execute("""
        SELECT p.id,p.source,p.offset,p.body,p.digest
        FROM passage_search JOIN passages p ON p.id=passage_search.rowid
        JOIN sources s ON s.id=p.source
        WHERE passage_search MATCH ? AND s.scope=? AND p.id<=?
        ORDER BY bm25(passage_search),p.id LIMIT ?
        """,(expression,scope,bound,limit)))
    def page(self,scope,snapshot,after=0,limit=4):
        if type(limit) is not int or not 1<=limit<=32:raise ValueError("Invalid page size")
        return self.rows(self.db.execute("""
        SELECT p.id,p.source,p.offset,p.body,p.digest FROM passages p
        JOIN sources s ON s.id=p.source WHERE s.scope=? AND p.id>? AND p.id<=?
        ORDER BY p.id LIMIT ?
        """,(scope,after,snapshot,limit)))
