"""Round 6 format-1 transport. Reuse GitHubStore admission and I/O, never native Journal tags."""
from contextlib import closing
import io
import json
import re

from bridge import checkpoint_custody as c
from bridge.github_journal import GitHubStore, API
from experiments.v9b_round6.lineage import OBJECT, MAX_GENERATIONS, LIMIT
from experiments.v9b_engine.checkpoint import regular, sha
from experiments.v9b_engine.resources import require, MIB

TAG = re.compile(r'r6-v1-([a-f0-9]{64})-([a-f0-9]{40})-(\d{12})-([a-f0-9]{64})')
MANIFEST = 'manifest.json'


def check(raw, binding, step, identity, parent):
    require(0 < len(raw) <= 2*MIB and c.sha(raw) == identity, 'manifest digest')
    doc = json.loads(raw)
    require(c.encoded(doc) == raw and doc['format'] == 1 and doc['binding'] == binding
            and doc['parent_sha256'] == parent and type(doc['step']) is int
            and doc['step'] == step and 0 < step <= 2**24
            and isinstance(doc['progress'],dict) and 0 < len(doc['parts']) <= 256,
            'lineage metadata')
    names = set()
    for name,size,h in doc['parts']:
        require(OBJECT.fullmatch(name) and name.endswith('.safetensors') and name not in names
                and type(size) is int and 0 < size <= 129*MIB and c.HEX.fullmatch(h),
                'unsafe or duplicate part')
        names.add(name)
    require(sum(p[1] for p in doc['parts']) <= c.MAX_TOTAL,'transfer cap')
    return doc


class LineageStore(GitHubStore):
    """One admitted writer. External trusted head pin mandatory in both directions."""
    fixture = False

    def tag(self, step, identity):
        return f'r6-v1-{self.binding}-{self.source}-{step:012d}-{identity}'

    def entries(self):
        rows = []
        self.check_repo()
        for r in self._pages(API+'/releases'):
            match = TAG.fullmatch(r.get('tag_name',''))
            if match and (match[1],match[2]) == (self.binding,self.source):
                require(type(r['id']) is int and type(r['draft']) is bool
                        and (r['draft'] or r.get('immutable') is True), 'mutable release')
                rows.append((int(match[3]),match[4],r))
        require(len(rows) <= MAX_GENERATIONS and len({a for a,_,_ in rows}) == len(rows),
                'release fork')
        return sorted(rows,key=lambda row:row[0])

    def _spec(self, name):
        return self.specs[name]

    def _bytes(self, name, size, h):
        spec = dict(name=name,size=size,sha256=h)
        self._asset(self.assets[name],spec)
        with closing(self.read(self.active,name)) as stream:
            buf = io.BytesIO()
            c.verify_stream(stream,spec,buf)
            return buf.getvalue()

    def _put_once(self,name,data):
        self.specs[name] = dict(name=name,size=len(data),sha256=c.sha(data))
        if name not in self.assets:
            self.write(self.active,name,io.BytesIO(data))
        self._bytes(name,len(data),c.sha(data))

    def _open_log(self,log):
        log._guard()
        require(log.fixture == self.fixture and log.bound is not None
                and log.binding == self.binding, 'unbound journal or wrong scope')
        return log._chain()

    def sync(self,log,*,expected):
        docs = self._open_log(log)
        require(docs and docs[-1]['sha256'] == expected, 'sync pin')
        existing = self.entries()
        require(len(existing) <= len(docs) and
                [(s,h) for s,h,_ in existing] ==
                [(d['step'],d['sha256']) for d in docs[:len(existing)]], 'rollback or fork')
        seen = set()
        parent = log.parent
        for i,d in enumerate(docs):
            log._guard()
            s,h = d['step'],d['sha256']
            raw = (log.path/('obj-'+h[:32]+'.json')).read_bytes()
            check(raw,self.binding,s,h,parent)
            self.active,self.doc,self.specs = h,dict(step=s),{}
            self.assets,self.rel = {},None
            if i < len(existing):
                self._load(existing[i][2])
                require(not self.rel['draft'] or i == len(existing)-1,'interior draft')
            else:
                self.mkdir(h)
            names = {MANIFEST}
            for j,part in enumerate(d['parts']):
                if part[2] in seen:
                    continue
                name = f'part-{j:04d}.safetensors'
                names.add(name)
                if self.rel['draft']:
                    self._put_once(name,log._read(part))
                else:
                    self._asset(self.assets[name],dict(size=part[1],sha256=part[2]))
                seen.add(part[2])
            if self.rel['draft']:
                self._put_once(MANIFEST,raw)
            self._asset(self.assets[MANIFEST],dict(size=len(raw),sha256=h))
            require(set(self.assets) == names,'foreign remote members')
            if self.rel['draft']:
                log._guard()
                self.check_repo()
                current = self.entries()
                require([(a,b) for a,b,_ in current] ==
                        [(z['step'],z['sha256']) for z in docs[:i+1]]
                        and current[-1][2]['id'] == self.rel['id'], 'publication race')
                r = self._json('PATCH',API+'/releases/'+str(self.rel['id']),
                               json={'draft':False,'make_latest':'false'})
                require(r['id']==self.rel['id'] and not r['draft'] and r.get('immutable') is True
                        and r['tag_name']==self.tag(s,h),'publication not immutable')
            parent = h
        return parent

    def recover(self,log,*,expected):
        """Bind a fresh empty Lineage with the original parent first. Discard on error."""
        require(not self._open_log(log),'fresh destination required')
        rows = self.entries()
        require(rows and rows[-1][1] == expected and not any(r['draft'] for _,_,r in rows),
                'rollback or incomplete backup')
        parent = log.parent
        objects,markers = {},[]
        def put(name,data):
            p = log.path/name
            if p.exists():
                regular(p,len(data))
                require(sha(p)==c.sha(data),'conflicting local object')
            else:
                log._put(name,data)
        for step,h,r in rows:
            log._guard()
            self.select(step,h,r)
            size = self.assets[MANIFEST]['size']
            require(0 < size <= 2*MIB,'manifest cap')
            raw = self._bytes(MANIFEST,size,h)
            doc = check(raw,self.binding,step,h,parent)
            names = {MANIFEST}
            for j,(local,n,key) in enumerate(doc['parts']):
                if key in objects:
                    previous = objects[key]
                    if previous != local:
                        put(local,log._read([previous,n,key]))
                    else:
                        regular(log.path/local,n)
                    continue
                remote = f'part-{j:04d}.safetensors'
                names.add(remote)
                put(local,self._bytes(remote,n,key))
                objects[key] = local
            require(set(self.assets)==names,'foreign assets')
            put('obj-'+h[:32]+'.json',raw)
            markers.append(f'commit-{step:012d}-{h}')
            parent = h
        log._guard()
        require(not log._scan()[0] and log.size <= LIMIT,'destination advanced')
        for marker in markers:
            log._put(marker,b'')
        require(log._chain()[-1]['sha256']==expected,'head mismatch')
        log.bound = None  # force a new native restore and model/optimizer checks
        return expected

    def publish(self,*args,**kwargs):
        raise ValueError('use sync for Lineage')

    def restore_latest(self,*args,**kwargs):
        raise ValueError('use recover for Lineage')


class Mirror:
    """Publish only committed bytes while the CPU trains. Join before the next save or lease exit."""
    def __init__(self,remote,log,*,async_io=False,thread_safe_lease=False):
        require(not async_io or thread_safe_lease is True,'thread-safe lease required')
        self.remote,self.log = remote,log
        self.async_io = async_io
        self.worker = self.pending = None
        self.active = False
        self.published = []

    def __enter__(self):
        from concurrent.futures import ThreadPoolExecutor
        require(not self.active,'busy mirror')
        self.log._guard()
        if self.async_io:
            self.worker = ThreadPoolExecutor(max_workers=1)
        self.active = True
        return self

    def barrier(self):
        if self.pending is not None:
            self.published.append(self.pending.result())
            self.pending = None

    def save(self,student):
        require(self.active and student.journal is self.log,'journal mismatch')
        self.barrier()
        record = student.save()
        if self.worker is not None:
            self.pending = self.worker.submit(self.remote.sync,self.log,expected=record['sha256'])
        else:
            self.published.append(self.remote.sync(self.log,expected=record['sha256']))
        return record

    def __exit__(self,*exc):
        try:
            self.barrier()
        finally:
            self.active = False
            if self.worker is not None:
                self.worker.shutdown(wait=True)
                self.worker = None
