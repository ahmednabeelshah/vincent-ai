// OpenCode v2 Promise plugin. It accepts only the pinned provider/model identities.
export default {
  id: 'vincent-free-research',
  async setup(ctx) {
    const allowed = new Set(ctx.options.models);
    const requireFree = ({model}) => {
      if (!allowed.has(model.providerID + '/' + (model.modelID ?? model.id))) {
        throw Error('Vincent requires an allowlisted zero-price OpenCode model');
      }
    };
    await ctx.model.transform(editor => {
      for (const model of editor.list()) {
        if (!allowed.has(model.providerID + '/' + model.id)) editor.remove(model.providerID, model.id);
      }
    });
    await ctx.session.hook('experimental.model.resolve', requireFree);
    if (ctx.options.automated) {
      await ctx.session.hook('context', event => {
        for (const id of Object.keys(event.tools)) delete event.tools[id];
      });
      await ctx.session.hook('retry', event => {
        event.decision = {retry: false};
      });
    }
  },
};
