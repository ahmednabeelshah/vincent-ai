const sha256=async value=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(value))),b=>b.toString(16).padStart(2,'0')).join('');
const errorClasses=new Set(['format','sign','magnitude','rounding','wrong_value','checker_error','unit','units','missing','dimension','direction','parse','transport']);

async function readArm(arm,read,files) {
 const path=arm+'/journal.jsonl';
 const raw=await read(path);
 if(typeof raw!=='string'||raw.length>4*1024*1024||!/^[a-f0-9]{64}$/.test(files[path]??'')||await sha256(raw)!==files[path])throw Error('Journal digest mismatch');
 const lines=raw.split(/\r?\n/).filter(Boolean);
 if(lines.length<481||lines.length>3000)throw Error('Unexpected journal size');
 const rows=new Map();
 for(const line of lines.slice(1)) {
  const row=JSON.parse(line);
  if(row.type!=='result')continue;
  if(typeof row.item!=='string'||rows.has(row.item)||!/^[a-f0-9]{64}$/.test(row.item_sha256??'')||
     typeof row.family!=='string'||typeof row.correct!=='boolean')throw Error('Invalid score journal row');
  rows.set(row.item,row);
 }
 if(rows.size!==480)throw Error('Incomplete score journal');
 return rows;
}

export async function diagnoseGuardedScores({manifest,read}) {
 if(manifest?.source_run!==796271048415010||manifest?.checkpoint_step!==900||!manifest.files||typeof read!=='function')
  throw Error('Unexpected checkpoint evidence');
 const [base,candidate]=await Promise.all(['base','candidate'].map(arm=>readArm(arm,read,manifest.files)));
 const guarded={funding:{pairs:0,retained:0,gained:0,lost:0,still_incorrect:0,lost_error_classes:{}},
                risk:{pairs:0,retained:0,gained:0,lost:0,still_incorrect:0,lost_error_classes:{}}};
 for(const [id,b] of base) {
  const c=candidate.get(id);
  if(!c||c.item_sha256!==b.item_sha256||c.family!==b.family)throw Error('Paired journal identity mismatch');
  if(!Object.hasOwn(guarded,b.family))continue;
  const g=guarded[b.family];g.pairs++;
  if(b.correct&&c.correct)g.retained++;
  else if(!b.correct&&c.correct)g.gained++;
  else if(b.correct&&!c.correct) {
   g.lost++;
   const k=errorClasses.has(c.error_class)?c.error_class:'other';
   g.lost_error_classes[k]=(g.lost_error_classes[k]??0)+1;
  } else g.still_incorrect++;
 }
 if(guarded.funding.pairs!==60||guarded.risk.pairs!==60)throw Error('Guarded family coverage mismatch');
 return {source_run:manifest.source_run,checkpoint_step:900,paired_rows:base.size,guarded};
}
