// Gate the full primary step before OpenCode can dispatch any streamed tool call.
const maxBytes = 384 * 1024;
const maxReasoning = 24_000;
const stepDeadline = 55_000;
const complete = new Set(['stop', 'end', 'tool_calls', 'function_call']);
const filtered = new Set(['content_filter', 'sensitive']);
const marker = 'VINCENT_INCOMPLETE_RESPONSE';

function repeats(text) {
  const words = text.trim().toLowerCase().split(/\s+/).slice(-96);
  for (let width = 8; width <= 32 && width * 3 <= words.length; width++) {
    const tail = words.slice(-width).join(' ');
    if (tail === words.slice(-2 * width, -width).join(' ') &&
        tail === words.slice(-3 * width, -2 * width).join(' ')) return true;
  }
  return false;
}

function rejected(reason) {
  return Response.json({error: {message: marker + ': ' + reason, type: marker}},
    {status: 502, headers: {'x-should-retry': 'true'}});
}

export async function guardPrimary(event) {
  const response = event.response;
  if (event.kind !== 'primary' || event.model.providerID !== 'opencode' ||
      !response.ok || !response.body || !response.headers.get('content-type')?.includes('text/event-stream')) return;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const buffers = [];
  let pending = '', reasoning = '', bytes = 0, finish, visible = false, calls = false, lastCheck = 0;
  let timedOut, watchdog;
  const deadline = new Promise(resolve => { watchdog = setTimeout(() => resolve({timeout: true}), stepDeadline); });
  try {
    while (true) {
      const chunk = await Promise.race([reader.read(), deadline]);
      if (chunk.timeout) { timedOut = true; break; }
      if (chunk.done) break;
      bytes += chunk.value.byteLength;
      if (bytes > maxBytes) { event.response = rejected('stream budget'); return; }
      buffers.push(chunk.value);
      pending += decoder.decode(chunk.value, {stream: true});
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (!data || data === '[DONE]') continue;
        const update = JSON.parse(data);
        // Preserve provider refusals and structured errors. They are not an alternate-model trigger.
        if (update.error) {
          event.response = replay(response, buffers);
          return;
        }
        const choice = update.choices?.[0];
        if (!choice) continue;
        const delta = choice.delta ?? {};
        visible ||= Boolean(delta.content?.trim());
        calls ||= Boolean(delta.tool_calls?.length || delta.function_call);
        reasoning += delta.reasoning_content ?? delta.reasoning ?? '';
        finish = choice.finish_reason ?? finish;
        if (filtered.has(finish)) {
          event.response = replay(response, buffers);
          return;
        }
        if (reasoning.length - lastCheck >= 160) {
          if (repeats(reasoning.slice(-1800))) { event.response = rejected('repeating reasoning'); return; }
          lastCheck = reasoning.length;
        }
        if (reasoning.length > maxReasoning) { event.response = rejected('reasoning budget'); return; }
      }
    }
    event.response = timedOut || !complete.has(finish) || !(visible || calls)
      ? rejected(timedOut ? 'step deadline' : 'missing or incomplete finish')
      : replay(response, buffers);
  } catch {
    event.response = rejected('unreadable stream');
  } finally {
    clearTimeout(watchdog);
    void reader.cancel().catch(() => {});
  }
}

function replay(original, chunks) {
  const headers = new Headers(original.headers);
  headers.delete('content-length');
  headers.delete('content-encoding');
  return new Response(new Blob(chunks), {status: original.status, headers});
}
