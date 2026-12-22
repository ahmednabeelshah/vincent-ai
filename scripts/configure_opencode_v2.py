#!/usr/bin/env python3
"""OpenCode V2 local config repair; execute only after production admission."""
import json, os, pathlib, re, shutil, tempfile
root=pathlib.Path(os.environ.get("XDG_CONFIG_HOME",pathlib.Path.home()/".config"))/"opencode"
paths=[p for p in (root/"opencode.json",root/"opencode.jsonc") if p.is_file()]
matches=[]
for p in paths:
    try:
        obj=json.loads(p.read_text())
    except (ValueError,OSError):
        raise SystemExit("Existing config is JSONC or unreadable; edit the existing mcp.servers.vincent OAuth object manually using the runbook; nothing written.")
    server=obj.get("mcp",{}).get("servers",{}).get("vincent")
    if isinstance(server,dict): matches.append((p,obj,server))
if len(matches)!=1: raise SystemExit("Expected exactly one existing V2 global vincent server; nothing written.")
p,obj,server=matches[0]
if server.get("url")!="https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp" or server.get("type")!="remote": raise SystemExit("Unexpected server URL or type; nothing written.")
with open("/dev/tty") as tty:
    print("Enter dedicated public Auth0 client ID: ",end="",flush=True)
    client=tty.readline().strip()
if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}",client): raise SystemExit("Invalid public client ID; nothing written.")
server["oauth"]={"client_id":client,"scope":"vincent:read","callback_port":19876,"redirect_uri":"http://127.0.0.1:19876/callback"}
backup=p.with_name(p.name+".vincent-opencode.bak")
if backup.exists(): raise SystemExit("Backup already exists; inspect it and existing config before retrying. Nothing written.")
with backup.open("xb") as f: f.write(p.read_bytes())
backup.chmod(0o600)
fd,tmp=tempfile.mkstemp(prefix=".vincent-opencode-",dir=root)
try:
    with os.fdopen(fd,"w") as f: json.dump(obj,f,indent=2);f.write("\n")
    os.chmod(tmp,0o600);os.replace(tmp,p)
finally:
    if os.path.exists(tmp): os.unlink(tmp)
print("Updated only vincent OAuth; backup:",backup)
