// Scripted model transport. OpenCode still schedules sessions, requests approvals and executes native tools.
import {appendFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';

export default {
  id: 'vincent-runtime-fixture',
  async setup(ctx) {
    const calls = new Map();
    const injected = new Set();
    appendFileSync(ctx.options.log, JSON.stringify({kind: "setup"}) + "\n");
    await ctx.session.hook('http.request', async event => {
      const {agent, kind, sessionID} = event;
      const encoded = Buffer.from(await event.request.arrayBuffer());
      const decoded = encoded[0] === 0x1f && encoded[1] === 0x8b ? gunzipSync(encoded) : encoded;
      const input = JSON.parse(decoded.toString('utf8'));
      const tools = (input.tools ?? []).map(tool => tool.function?.name ?? tool.name);
      const count = calls.get(sessionID) ?? 0;
      const fail = kind === 'primary' && !injected.has(sessionID) && ['vincent-code', 'vincent-verify'].includes(agent);
      const step = kind === 'primary' ? ctx.options.steps[agent]?.[count] : null;
      if (fail) injected.add(sessionID);
      else if (kind === 'primary') calls.set(sessionID, count + 1);
      appendFileSync(ctx.options.log, JSON.stringify({agent, kind, sessionID, tools, count, model: event.model.id}) + '\n');
      const delta = fail && agent === 'vincent-code'
        ? {reasoning_content: 'repeat this verification plan and restate the initial task repeatedly '.repeat(20)}
        : step ? {tool_calls: [{
        index: 0, id: 'call_vincent_' + count, type: 'function',
        function: {name: step.name, arguments: JSON.stringify(step.args)},
      }]} : {content: 'runtime fixture complete'};
      const base = {id: 'chatcmpl-fixture', object: 'chat.completion.chunk', created: 1, model: input.model};
      const chunks = [
        {delta: {role: 'assistant'}, finish_reason: null},
        {delta, finish_reason: null},
        {delta: {}, finish_reason: fail ? (agent === 'vincent-code' ? 'stop' : 'unknown') : step ? 'tool_calls' : 'stop'},
      ];
      const body = chunks.map(choice => 'data: ' + JSON.stringify({...base, choices: [{index: 0, ...choice}]}) + '\n\n');
      event.response = new Response(body.join('') + 'data: [DONE]\n\n',
        {headers: {'Content-Type': 'text/event-stream'}});
    });
  },
};
