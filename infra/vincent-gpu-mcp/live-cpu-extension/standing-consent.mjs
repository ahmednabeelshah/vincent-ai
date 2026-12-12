// Owner consent is distinct from technical authorization. It never grants scopes or overrides a plan.
export function standingConsent(env){
 try{
  const p=JSON.parse(env.VINCENT_OWNER_STANDING_POLICY||'null');
  const expected=['download_weights','train','validate','resume','retry_reconciled'];
  const valid=p?.schema==='vincent-owner-standing-v1'&&p.account==='secondary'&&p.approved===true&&p.no_repeated_consent===true&&p.existing_infrastructure_only===true&&p.protect_checkpoints===true&&p.retain_runtime_authorization===true&&p.retain_budget_and_acl_checks===true&&Array.isArray(p.operations)&&p.operations.length===expected.length&&expected.every(x=>p.operations.includes(x));
  return {approved:!!valid,account:'secondary',operations:valid?expected:[],repeat_consent_required:!valid,technical_checks_required:true};
 }catch{return {approved:false,account:'secondary',operations:[],repeat_consent_required:true,technical_checks_required:true};}
}
