import {execFileSync} from 'node:child_process';
import {lstatSync, realpathSync} from 'node:fs';
import {basename, dirname, join, relative, resolve} from 'node:path';
import {guardPrimary} from './stream-guard.mjs';

// OpenCode v2 Promise hooks. Managed interactive sessions keep their existing
// credentials; retries stay on the same free provider and honor its cooldown.
const minimumDelay = 120_000;
const modelCooldown = 900_000;
const quotaHold = 86_400_000;
// Native grep searches hidden files. Remove matches in sensitive paths before
// any model sees the result, even when the requested search root was public.
const privatePath = /(?:^|[\/\\])(?:\.env[^/\\]*|\.git(?:-credentials)?|\.ssh|\.config|\.netrc|auth\.json|credentials\.json|checkpoints|[^/\\]+\.(?:pem|safetensors|ckpt))(?:$|[\/\\])/i;
const quotaCodes = /FreeLimit[A-Za-z]*Error|insufficient_quota|billing_hard_limit|free_limit_reached/i;

function canonical(path, missing = 0) {
  try {
    return realpathSync(path);
  } catch (error) {
    if (error.code !== 'ENOENT' || !missing || dirname(path) === path) throw error;
    // Do not treat a dangling symlink as a new file within the workspace.
    if (lstatSync(path, {throwIfNoEntry: false})) throw error;
    return join(canonical(dirname(path), missing - 1), basename(path));
  }
}

const repo = '(?: --repo ahmednabeelshah/vincent-ai)?';
const githubRead = new RegExp('^(?:gh auth status(?: --hostname github\\.com)?|' +
  'gh repo view(?: ahmednabeelshah/vincent-ai)?|' +
  'gh (?:issue|pr|run) list(?: --limit [1-9][0-9]?)?|' +
  'gh (?:issue view|pr (?:view|diff|checks)|run (?:view|watch)) [1-9][0-9]*(?: --log-failed)?)' + repo + '$');
const authStatus = /^gh auth status(?: --hostname github\.com)?$/;
const helperCommand = /^vincent-git (?:push|add(?: [A-Za-z0-9_.\/-]+)+|commit "[A-Za-z0-9][A-Za-z0-9 ._,:-]{0,119}")$/;

export default {
  id: 'vincent-free-research',
  async setup(ctx) {
    const allowed = new Set(ctx.options.models);
    const usable = new Set();
    const blocked = new Map();
    const incomplete = new Map();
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
      const recent = incomplete.get(event.sessionID);
      const rejected = recent?.until > now ? recent.models : new Set();
      const usableNow = model => (blocked.get(model) ?? 0) <= now && !rejected.has(model);
      if (!usableNow(name)) {
        const alternate = [...usable].find(usableNow);
        if (!alternate) throw Error('Vincent has no free model outside cooldown');
        event.model = { providerID: 'opencode', id: alternate.slice('opencode/'.length) };
      } else if (event.model.id === 'deepseek-v4.1-flash-free' && event.model.variant === 'max') {
        event.model = { ...event.model, variant: 'low' };
      }
    });
    await ctx.session.hook('http.response', guardPrimary);
    await ctx.session.hook('retry', event => {
      if (ctx.options.automated) {
        event.decision = { retry: false };
        return;
      }
      const name = identity(event.model);
      const error = event.error;
      if (usable.has(name) && /VINCENT_INCOMPLETE_RESPONSE|ended without finish_reason/i.test(
          error.message + (error.response?.body ?? ''))) {
        const now = Date.now();
        const previous = incomplete.get(event.sessionID);
        const models = previous?.until > now ? previous.models : new Set();
        models.add(name);
        incomplete.delete(event.sessionID);
        incomplete.set(event.sessionID, {models, until: now + modelCooldown});
        while (incomplete.size > 32) incomplete.delete(incomplete.keys().next().value);
        const alternate = [...usable].some(model => !models.has(model) && (blocked.get(model) ?? 0) <= now);
        event.decision = alternate && providerUntil <= now
          ? {retry: true, delay: 500} : {retry: false};
        return;
      }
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
      const workspace = ctx.options.workspace;
      const inside = path => path === workspace || path.startsWith(workspace + '/');
      await ctx.tool.hook('execute.before', event => {
        if (event.tool === 'shell') {
          const command = event.input?.command?.trim() ?? '';
          if (/\b(?:gh|vincent-git)\b/.test(command) &&
              !(githubRead.test(command) || (event.agent === 'vincent-code' && helperCommand.test(command)))) {
            throw Error('Use a scoped GitHub read or Vincent research Git command');
          }
        }
        if (!workspace) return;
        const field = event.tool === 'shell' ? 'workdir' :
          ['read', 'grep', 'glob', 'edit', 'write'].includes(event.tool) ? 'path' : null;
        if (!field) return;
        const original = event.input?.[field];
        if (event.tool === 'read' && original?.startsWith('skill://')) return;
        if (original !== undefined && typeof original !== 'string') return;
        let target;
        try {
          target = canonical(resolve(ctx.location.directory, original ?? '.'), event.tool === 'write' ? 24 : 0);
          if (!inside(target)) throw Error('outside workspace');
        } catch {
          throw Error('Tool path is unavailable or outside the selected workspace');
        }
        if (['read', 'edit', 'write'].includes(event.tool) && privatePath.test(relative(workspace, target))) {
          throw Error('Tool path is protected');
        }
      });
      await ctx.tool.hook('execute.after', event => {
        if (event.tool === 'shell' && event.status === 'completed' &&
            authStatus.test(event.input?.command?.trim() ?? '')) {
          const status = event.result.metadata?.exit === 0 ? 'GitHub CLI authentication is active.' :
            'GitHub CLI authentication status could not be confirmed.';
          event.result = {output: status, content: status};
          return;
        }
        if (event.tool !== 'grep' || event.status !== 'completed' || !Array.isArray(event.result.output)) return;
        if (event.result.output.some(match => privatePath.test(match.entry?.path ?? ''))) {
          event.result = {output: [], content: 'Search matched a protected path. Narrow the search to source files.'};
        }
      });
      await ctx.permission.hook('evaluate', event => {
        if (event.action === 'shell' && event.resources.some(resource => resource.startsWith('gh ') &&
            !githubRead.test(resource))) {
          event.effect = 'deny';
          return;
        }
        if (event.action === 'external_directory') {
          const permitted = resource => {
            if (!workspace || !resource.endsWith('/*')) return false;
            try {
              return inside(realpathSync(resource.slice(0, -2)));
            } catch {
              return false;
            }
          };
          if (!event.resources.every(permitted)) event.effect = 'deny';
          return;
        }
        if (event.action !== 'edit') return;
        if (workspace && event.resources.some(resource => {
          try { return !inside(canonical(resolve(ctx.location.directory, resource), 24)); }
          catch { return true; }
        })) {
          event.effect = 'deny';
          return;
        }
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
