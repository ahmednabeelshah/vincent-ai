// Scripted model transport. OpenCode still schedules sessions, requests approvals and executes native tools.
import {appendFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';

export default {
  id: 'vincent-runtime-fixture',
  async setup(ctx) {
    const calls = new Map();
    appendFileSync(ctx.options.log, JSON.stringify({kind: "setup"}) + "\n");
    await ctx.session.hook('http.request', async event => {
      const {agent, kind, sessionID} = event;
      const encoded = Buffer.from(await event.request.arrayBuffer());
      const decoded = encoded[0] === 0x1f && encoded[1] === 0x8b ? gunzipSync(encoded) : encoded;
      const input = JSON.parse(decoded.toString('utf8'));
      const tools = (input.tools ?? []).map(tool => tool.function?.name ?? tool.name);
      const count = calls.get(sessionID) ?? 0;
      const step = kind === 'primary' ? ctx.options.steps[agent]?.[count] : null;
      if (kind === 'primary') calls.set(sessionID, count + 1);
      const messages = input.messages ?? [];
      const result = messages.filter(m => m.role === 'tool').at(-1)?.content;
      appendFileSync(ctx.options.log, JSON.stringify({agent, kind, sessionID, tools, count, result}) + '\n');
      const delta = step ? {tool_calls: [{
        index: 0, id: 'call_vincent_' + count, type: 'function',
        function: {name: step.name, arguments: JSON.stringify(step.args)},
      }]} : {content: 'runtime fixture complete'};
      const base = {id: 'chatcmpl-fixture', object: 'chat.completion.chunk', created: 1, model: input.model};
      const chunks = [
        {delta: {role: 'assistant'}, finish_reason: null},
        {delta, finish_reason: null},
        {delta: {}, finish_reason: step ? 'tool_calls' : 'stop'},
      ];
      const body = chunks.map(choice => 'data: ' + JSON.stringify({...base, choices: [{index: 0, ...choice}]}) + '\n\n');
      event.response = new Response(body.join('') + 'data: [DONE]\n\n',
        {headers: {'Content-Type': 'text/event-stream'}});
    });
  },
};
