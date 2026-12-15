import {reviewBundle} from './file-admission.mjs';
import {createGitHubSource} from './github-source.mjs';

export const fileReviewDefinition = Object.freeze({
  name:'vincent_general_review_file',
  description:'Validate and hash a bounded source bundle from an immutable Vincent repository commit. No submission or execution approval.',
  inputSchema:{type:'object',properties:{
    commit:{type:'string',pattern:'^[a-f0-9]{40}$'},
    path:{type:'string',maxLength:240},
    dependencies:{type:'array',maxItems:3,items:{type:'string',maxLength:240}}
  },required:['commit','path','dependencies'],additionalProperties:false},
  annotations:{readOnlyHint:true,openWorldHint:true}
});

export async function reviewFileRequest(env,args,readSource=createGitHubSource) {
  const raw=env.VINCENT_GENERAL_SOURCE_REVIEW_POLICY;
  if(typeof raw!=='string'||raw.length>8192||!Array.isArray(args.dependencies)||args.dependencies.length>3)
    throw Error('File review unavailable');
  const policy=JSON.parse(raw);
  const repository=policy.repository;
  const roots=policy.roots;
  if(typeof repository!=='string'||!Array.isArray(roots)||!roots.length||roots.length>16)throw Error('File review policy invalid');
  const source=path=>({repository,commit:args.commit,path});
  return reviewBundle({
    policy:{repositories:{[repository]:roots}},
    entry:source(args.path),
    dependencies:args.dependencies.map(source),
    readBlob:readSource({repositories:[repository],token:env.VINCENT_GITHUB_READ_TOKEN})
  });
}
