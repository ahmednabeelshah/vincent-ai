// Submission admission for the protected native preflight.
export const submitPreflightDefinition = {
 name: 'vincent_general_submit_preflight',
 description: 'Request the registered Databricks GPU preflight, subject to execution and billing gates.',
 inputSchema: {type:'object', properties:{request_id:{type:'string',pattern:'^[a-f0-9]{32}$'}},
  required:['request_id'], additionalProperties:false},
 annotations:{readOnlyHint:false,idempotentHint:true,openWorldHint:true}
};

export async function submitPreflight({env, args, authorization, verifyExecuteScope,
 verifyRegistration, billingProvider, launch}) {
 if (!args || typeof args !== 'object' || Array.isArray(args) ||
     Object.keys(args).length !== 1 || typeof args.request_id !== 'string' ||
     !/^[a-f0-9]{32}$/.test(args.request_id)) return {status:'INVALID_ARGUMENT'};
 if (!await verifyExecuteScope(authorization)) return {status:'DENIED'};
 if (env.VINCENT_GENERAL_EXECUTION_ENABLED !== 'true') return {status:'EXECUTION_DISABLED'};
 if (!billingProvider || !launch) return {status:'HOLD_BILLING'};
 const registration = await verifyRegistration();
 if (registration.status !== 'REGISTRATION_VERIFIED' || registration.job_id !== 721781345840708 ||
     registration.capacity?.bounded_write_read_verified !== true) return {status:'HOLD_REGISTRATION'};
 const billing = await billingProvider(registration);
 if (billing?.zeroCostVerified !== true) return {status:'HOLD_BILLING'};
 return launch(args.request_id, authorization);
}
