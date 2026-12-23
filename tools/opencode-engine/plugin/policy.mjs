import {execFileSync} from 'node:child_process';

// OpenCode v2 Promise hooks. Managed interactive sessions keep their existing
// credentials; retries stay on the same free provider and honor its cooldown.
const minimumDelay = 120_000;
const modelCooldown = 900_000;
const quotaHold = 86_400_000;
// Native grep searches hidden files. Remove matches in sensitive paths before
// any model sees the result, even when the requested search root was public.
const privatePath = /(?:^|[\/\\])(?:\.env[^/\\]*|\.git(?:-credentials)?|\.ssh|\.config|\.netrc|auth\.json|credentials\.json|checkpoints|[^/\\]+\.(?:pem|safetensors|ckpt))(?:$|[\/\\])/i;
const quotaCodes = /FreeLimit[A-Za-z]*Error|insufficient_quota|billing_hard_limit|free_limit_reached/i;

export default {
  id: 'vincent-free-research',
  async setup(ctx) {
    const allowed = new Set(ctx.options.models);
    const usable = new Set();
    const blocked = new Map();
    let providerUntil = 0;
    const identity = model => model.providerID + '/' + model.id;
    await ctx.model.transform(editor => {
      usable.clear();
      for (const model of editor.list()) {
        const free = model.cost.length > 0 && model.cost.every(tier =>
          [tier.input, tier.output, tier.cache?.read, tier.cache?.write].every(price => price === 0)
        );
        const name = identity(model);
        if (free && allowed.has(name)) usable.add(name);
        else editor.remove(model.providerID, model.id);
      }
    });
    await ctx.session.hook('experimental.model.resolve', event => {
      const name = identity(event.model);
      if (!usable.has(name)) throw Error('Vincent requires an allowlisted zero-price OpenCode model');
      if (ctx.options.automated) return;
      const now = Date.now();
      if (providerUntil > now) throw Error('Vincent is waiting for the OpenCode Free provider cooldown');
      if ((blocked.get(name) ?? 0) <= now) return;
      const alternate = [...usable].find(model => (blocked.get(model) ?? 0) <= now);
      if (!alternate) throw Error('Vincent has no free model outside cooldown');
      event.model = { providerID: 'opencode', id: alternate.slice('opencode/'.length) };
    });
    await ctx.session.hook('retry', event => {
      if (ctx.options.automated) {
        event.decision = { retry: false };
        return;
      }
      const name = identity(event.model);
      const error = event.error;
      if (!usable.has(name) || !(error.status === 429 || /\b429\b|rate.limit|too many requests/i.test(error.message))) return;
      const now = Date.now();
      const providerDelay = Number.isSafeInteger(error.retryAfterMs) ? error.retryAfterMs : 0;
      const delay = Math.max(minimumDelay, providerDelay);
      const exhausted = quotaCodes.test(error.message + (error.response?.body ?? ''));
      providerUntil = Math.max(providerUntil, now + (exhausted ? Math.max(delay, quotaHold) : delay));
      blocked.set(name, Math.max(blocked.get(name) ?? 0, providerUntil + modelCooldown));
      const alternate = [...usable].some(model => model !== name && (blocked.get(model) ?? 0) <= providerUntil);
      event.decision = !exhausted && alternate && event.attempt < allowed.size
        ? { retry: true, delay: providerUntil - now }
        : { retry: false };
    });
    if (!ctx.options.automated) {
      await ctx.tool.hook('execute.after', event => {
        if (event.tool !== 'grep' || event.status !== 'completed' || !Array.isArray(event.result.output)) return;
        if (event.result.output.some(match => privatePath.test(match.entry?.path ?? ''))) {
          event.result = {output: [], content: 'Search matched a protected path. Narrow the search to source files.'};
        }
      });
      await ctx.permission.hook('evaluate', event => {
        if (event.action !== 'edit') return;
        let branch = '';
        try {
          branch = execFileSync('git', ['branch', '--show-current'], {
            cwd: ctx.location.directory, encoding: 'utf8', timeout: 3000, stdio: ['ignore', 'pipe', 'ignore'],
          }).trim();
        } catch {
          // A moved session, a detached checkout or an unavailable Git must fail closed.
        }
        if (!branch.startsWith('research/')) event.effect = 'deny';
      });
    }
    await ctx.session.hook('context', event => {
      const tools = new Set(ctx.options.roleTools?.[event.agent] ?? []);
      for (const id of Object.keys(event.tools)) {
        if (!tools.has(id)) delete event.tools[id];
      }
    });
  },
};
