"""Disposable job-local rehearsal of native publication. No remote storage capability."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile

from bridge import checkpoint_custody as custody
from experiments.v9b_engine.checkpoint import Journal
from experiments.v9b_engine.durable_fit import DurableJournal
from experiments.v9b_engine.resources import MIB,require
from experiments.v9b_round5.scope import require_fixture_scope

# Source of the unchanged native adapter. The experiment protocol independently binds
# the caller, exact data and implementation. No existing generation is addressable.
ADAPTER = '9d9b589fb99c0e4aeb3f1ad07de66243960c5b08'


class _Files:
    def __init__(self,root):
        self.root = root/'objects'
        self.root.mkdir(mode=0o700)
        self.written = 0

    def mkdir(self,key):
        require(custody.HEX.fullmatch(key),'invalid key')
        (self.root/key).mkdir(mode=0o700,exist_ok=True)

    def _path(self,key,name):
        require(custody.HEX.fullmatch(key) and (name==custody.MARKER or custody.NAME.fullmatch(name)),
                'unknown object')
        p = self.root/key/name
        require(not p.is_symlink() and not p.parent.is_symlink(),'unsafe object')
        return p

    def exists(self,key,name):
        return self._path(key,name).exists()

    def read(self,key,name):
        return self._path(key,name).open('rb')

    def write(self,key,name,source):
        with self._path(key,name).open('xb') as out:
            shutil.copyfileobj(source,out,custody.BLOCK)
            out.flush()
            os.fsync(out.fileno())
            self.written += out.tell()


class _Transient(DurableJournal):
    """Exercise DurableJournal.save and _publish on temporary private files only.
    No production constructor, provider, admissions, credentials or remote namespace.
    """
    def __init__(self,root,store,binding,resume):
        require(type(store) is _Files and store.root.parent==root and root.parent==Path('/tmp')
                and not root.is_symlink() and root.stat().st_uid==os.getuid()
                and not root.stat().st_mode&0o077,'job scratch only')
        Journal.__init__(self,root/('read' if resume else 'write'),binding)
        self.source,self.store,self.github = ADAPTER,store,None
        self.published,self.github_published = [],[]
        self.resume_pin = resume
        self.remaining = 1024*MIB


@contextmanager
def isolated(*,fixture):
    require_fixture_scope(fixture)
    if not fixture:
        custody.private_scope()
        require('GITHUB_ACTIONS' not in os.environ and
                Path('/Volumes/workspace/default/vincent_checkpoints').is_dir(),'private worker only')
    require(shutil.disk_usage('/tmp').free>=5*1024*MIB,'scratch headroom')
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='vincent-r8-check-') as path:
        root = Path(path)
        store = _Files(root)
        yield root,store,lambda binding,resume=None: _Transient(root,store,binding,resume)
