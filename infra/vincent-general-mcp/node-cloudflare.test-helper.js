// Node does not load Workers builtins. Supply base classes only, never live bindings.
import {registerHooks} from 'node:module';
registerHooks({
  resolve(name, context, nextResolve) {
    if (name==='cloudflare:workers') return {url:'data:text/javascript,export class DurableObject {} export class WorkflowEntrypoint {}',shortCircuit:true};
    return nextResolve(name,context);
  }
});
